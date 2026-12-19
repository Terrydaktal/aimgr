"""Bounded background work, device admission and ownership of on-demand units."""

import asyncio
import json
import logging
import time
from collections import Counter
from pathlib import Path

from handover import Handover
from adaptive import Adaptive
from telemetry.operations import current_job
from telemetry.usage import Usage, budgets, read_peaks, current_residency


from policy import Policy
from placement import Placement
from residency import Residency
from batching import Batcher
from admission import Admission, Deferred


def gpu_stats(cfg):
    try:
        base = Path(cfg["gpu"]["sysfs"])
        used, total = (
            int((base / ("mem_info_vram_" + k)).read_text()) for k in ("used", "total")
        )
        return {
            "used_mib": used // 2**20,
            "total_mib": total // 2**20,
            "free_mib": (total - used) // 2**20,
            "headroom_mib": cfg["gpu"]["headroom_mib"],
        }
    except (KeyError, OSError, ValueError):
        return {}


class Scheduler(Admission):
    def __init__(self, manager):
        self.manager = manager
        self.policy = manager.cfg.get("scheduler", {})
        self.lanes = {
            n: asyncio.Lock() for n, w in manager.workers.items() if "idle_seconds" in w
        }
        self.gpu = asyncio.Lock()
        self.text_gpu = asyncio.Lock()
        self.policy_queue = Policy()
        self.notify = self.policy_queue.notify
        self.placement = Placement()
        self.residency = Residency(self)
        self.batcher = Batcher()
        self._pending_peaks = False
        self.bulk_until = {}
        self.buffered = 0
        self.clients = {name: {} for name in self.lanes}
        self.leases = {}
        self.start_times = {}
        self.path = None
        self.last = {}
        self.reason = {}
        self.waiting = {}
        self.yields = Counter()
        self.releasing = set()
        self.tasks = set()
        self.retry_at = {}
        self.prefer_cpu = set()
        self.switch = Handover(self)
        self.usage = Usage()
        self.peaks = {}
        self.peak_path = None
        self.adaptive = Adaptive()
        self.revisions = Counter()

    def restore(self, path):
        # XDG_RUNTIME_DIR survives a manager restart but not a reboot.
        self.path = path
        self.switch.restore(path)
        self.peak_path = path.with_name("aimgr-worker-peaks.json")
        runtime_peaks = read_peaks(self.manager.workers, self.peak_path)
        for n, value in runtime_peaks.items():
            self.peaks[n] = max(self.peaks.get(n, 0), value)
        try:
            for key, row in json.loads(self.peak_path.read_text()).items():
                if (
                    key in self.lanes
                    and row.get("build")
                    and row.get("model") == self.manager.workers[key]["model"]
                ):
                    self.adaptive.builds[key] = row["build"]
                    if isinstance(row.get("shapes"), dict):
                        self.adaptive.samples.setdefault(key, {}).update(
                            {
                                k: v
                                for k, v in list(row["shapes"].items())[:256]
                                if len(k) < 48 and type(v) is int and 0 < v <= 2**40
                            }
                        )
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        if self.peaks:
            self._write_peaks()
        if path.exists():
            data = json.loads(path.read_text())
            for name, lease in data.items():
                if name in self.lanes and lease.get("id"):
                    self.leases[name] = lease
                    self.reason[name] = lease.get("reason")
                    self.retry_at[name] = (
                        time.monotonic() + self.policy["promotion_retry_seconds"]
                    )
                    self.last[name] = time.monotonic()

    def observe(self, sample, vram):
        self.usage.sample(sample, vram)
        sample = sample or {}
        used, total = sample.get("vram_used_bytes"), sample.get("vram_total_bytes")
        if type(used) is int and type(total) is int and 0 <= used <= total:
            self.residency.capacity((total - used) // 2**20)
        changed = False
        for name, value in (vram or {}).items():
            if name in self.adaptive.profiles and self.manager.metrics[name]["active"]:
                if self.adaptive.sample(name, value):
                    changed = True
            if self.manager.workers[name].get("budget_mib") and value > self.peaks.get(
                name, 0
            ):
                self.peaks[name] = value
                changed = True
        if changed:
            self.residency.dirty = True
            self.persist_peaks()

    def persist_peaks(self):
        # Store a single latest value per event-loop turn, synchronously only
        # for offline callers. Admission performs a barrier before GPU startup.
        if not self.peak_path:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return self._write_peaks()
        self._pending_peaks = True
        if getattr(self, "writer", None) is None or self.writer.done():
            self.writer = loop.create_task(self._flush_peaks())
            self.tasks.add(self.writer)
            self.writer.add_done_callback(self.tasks.discard)

    async def _flush_peaks(self):
        while self._pending_peaks:
            self._pending_peaks = False
            await asyncio.to_thread(self._write_peaks, self._peak_data())

    def _peak_data(self):
        return {
            n: {
                "model": self.manager.workers[n]["model"],
                "bytes": b,
                "build": self.adaptive.builds.get(n),
                "shapes": dict(self.adaptive.samples.get(n, {})),
                "profile": self.adaptive.profiles.get(n),
            }
            for n, b in self.peaks.items()
        }

    def _write_peaks(self, data=None):
        if self.peak_path:
            tmp = self.peak_path.with_suffix(".tmp")
            try:
                tmp.write_text(json.dumps(self._peak_data() if data is None else data))
                tmp.replace(self.peak_path)
            except OSError:
                logging.getLogger(__name__).warning(
                    "Could not persist GPU memory peaks"
                )

    def save(self):
        if self.path:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.leases))
            tmp.replace(self.path)

    def changed(self, name, report, automatic):
        if name not in self.lanes:
            return
        self.retry_at[name] = time.monotonic() + self.policy["promotion_retry_seconds"]
        self.revisions[name] += 1
        self.residency.reconsider.discard(name)
        if not report.get("started"):
            self.residency.opportunities(released=True)
        if report.get("started"):
            self.start_times[name] = time.monotonic()
        if automatic and report.get("started") and report.get("InvocationID"):
            self.leases[name] = {
                "id": report["InvocationID"],
                "device": report["device"],
                "reason": report.get("fallback_reason"),
            }
            self.last[name] = time.monotonic()
        else:
            self.leases.pop(name, None)
        self.notify()
        self.reason[name] = report.get("fallback_reason")
        self.save()

    def breakdown(self, name):
        if name not in self.clients:
            return {}
        return {
            "executing_gpu": name in self.switch.running_gpu,
            "clients": {k: dict(v) for k, v in self.clients[name].items()},
            "waiting_for": self.waiting.get(name),
            "chat_yields": self.yields[name],
        }

    def restore_capacity(self):
        memory = gpu_stats(self.manager.cfg)
        # Leave room for driver allocations as well as the fixed safety margin.
        return memory["total_mib"] - memory["headroom_mib"] - 512 if memory else 0

    def spare_mib(self, name, active):
        """Project remaining headroom immediately before dispatch to a warm GPU."""
        cfg = self.manager.cfg
        memory = gpu_stats(cfg)
        if not memory:
            return None
        resident = current_residency(cfg)
        limits = budgets(self.manager.workers, self.peaks)
        peers = active | set(resident) | {name}
        if self.switch.suspended:
            peers.discard(self.switch.parked)
        if peers - limits.keys():
            return None
        growth = sum(max(0, limits[n] - resident.get(n, 0) // 2**20) for n in peers)
        return memory["free_mib"] - memory["headroom_mib"] - growth

    async def dispatch_margin(self, name):
        m = self.manager
        if not m.cfg.get("watch_systemd"):
            return None
        active = set(self.switch.running_gpu)
        for peer, w in m.workers.items():
            if peer == name or peer == self.switch.parked and self.switch.suspended:
                continue
            unit = w.get("gpu_unit") or (
                w.get("unit") if w["device"] == "gpu" else None
            )
            if unit and await m.unit_state(unit) not in ("inactive", "failed"):
                active.add(peer)
        margin = await asyncio.to_thread(self.spare_mib, name, active)
        if margin is None or margin < 0:
            raise Deferred("Waiting for safe GPU memory headroom")
        return margin

    def idle_for(self, name):
        base = self.adaptive.idle(name, self.manager.workers[name]["idle_seconds"])
        recent = sum(t > time.monotonic() - 300 for t in self.adaptive.recent[name])
        return self.residency.retention(name, self.placement.idle(name, base, recent))

    def snapshot(self):
        """Read only in-memory scheduling state, without probing or waking workers."""
        m = self.manager
        return {
            "schema": "urn:aimgr:scheduling:v1",
            "handover": self.switch.state(),
            "buffered_bytes": self.buffered,
            "policy": {
                key: self.policy[key]
                for key in (
                    "max_pending",
                    "queue_seconds",
                    "chat_idle_seconds",
                    "buffer_mib",
                    "promotion_retry_seconds",
                )
                if key in self.policy
            },
            "workers": {
                name: {
                    "active": counts["active"],
                    "queued": counts["queued"],
                    "waiting_for": self.waiting.get(name),
                    "chat_yields": self.yields.get(name, 0),
                    "draining": name in m.draining,
                    "blocked": name in m.blocked,
                    "transition": m.transition.get(name),
                }
                for name, counts in m.metrics.items()
            },
        }

    def status(self, name):
        stats = self.manager.metrics[name]
        result = {
            "queued": stats["queued"],
            "requests": stats["requests"],
            "last_request": stats["last_request"],
            "automatic": name in self.leases,
            **self.breakdown(name),
            "reason": self.waiting.get(name) or self.reason.get(name),
        }
        if self.manager.workers[name].get("budget_mib"):
            result["effective_budget_mib"] = budgets(self.manager.workers, self.peaks)[
                name
            ]
            profile = self.adaptive.profiles.get(name)
            peak = self.adaptive.samples.get(name, {}).get(
                profile, self.peaks.get(name)
            )
            result["measured_peak_bytes"] = peak
            result["workload"] = profile
            if peak:
                result["effective_budget_mib"] = budgets(
                    self.manager.workers, {name: peak}
                )[name]
        if time.monotonic() - self.usage.observed < 2.5:
            result["resident_gpu_bytes"] = self.usage.vram.get(name)
        if name in self.leases and not stats["queued"] and not stats["active"]:
            result["idle_remaining_seconds"] = max(
                0,
                round(
                    max(
                        self.last[name] + self.idle_for(name),
                        self.bulk_until.get(name, 0),
                    )
                    - time.monotonic()
                ),
            )
        return result

    async def background(self, operation, *, wait_on_cancel=False):
        # A client disconnect must not cancel systemctl halfway through a start.
        task = asyncio.create_task(operation)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # Short-lived HTTP clients can close immediately after the last
            # response byte. Keep the worker lane until recycling finishes.
            if wait_on_cancel:
                await asyncio.shield(task)
            raise

    async def release(self, name, *, recycle=False):
        m = self.manager
        lease = self.leases.get(name)
        if (
            not lease
            or name in m.transition
            or name in m.draining
            or m.metrics[name]["active"]
            or (m.metrics[name]["queued"] and not recycle)
        ):
            return
        info = await m.inspect(name)
        if self.leases.get(name) is not lease:
            return
        if info["worker_state"] in ("offline", "failed") or (
            info.get("invocation") and info["invocation"] != lease["id"]
        ):
            self.changed(name, {}, False)
            return
        if info["worker_state"] not in ("ready", "unloaded"):
            return
        if (
            (m.metrics[name]["queued"] and not recycle)
            or m.metrics[name]["active"]
            or name in m.draining
        ):
            return
        self.releasing.add(name)
        try:
            result = await m.manage(
                {"target": name, "action": "stop", "expected_invocation": lease["id"]},
                automatic=True,
            )
        finally:
            self.releasing.discard(name)
        if result["code"]:
            self.reason[name] = result.get("error") or "Unload deferred"

    async def reclaim(self, target):
        """Free idle automatic GPU workers for an explicit change of GPU owner."""
        if self.leases and await self.manager.unit_state(
            self.manager.workers[target]["unit"]
        ) in ("inactive", "failed"):
            for n, lease in list(self.leases.items()):
                if n != target and lease["device"] == "gpu":
                    await self.release(n)

    def handover_blocks_gpu(self):
        """Allow managed peers while audio holds a borrowed GPU, never during a switch."""
        audio = self.manager.cfg.get("audio")
        return (
            self.switch.busy()
            or self.switch.lock.locked()
            or (
                bool(self.switch.parked)
                and not (
                    self.manager.workers.get(audio, {}).get("gpu_policy") == "shared"
                    and self.leases.get(audio, {}).get("device") == "gpu"
                    and audio not in self.manager.transition
                )
            )
        )

    async def promote(self, name):
        m = self.manager
        lease = self.leases.get(name)
        if (
            not lease
            or name in self.prefer_cpu
            or m.workers[name].get("cpu_only")
            or lease["device"] != "cpu"
            or self.handover_blocks_gpu()
            or self.gpu.locked()
            or self.text_gpu.locked()
        ):
            return
        if (
            name in m.transition
            or name in m.draining
            or m.metrics[name]["queued"]
            or m.metrics[name]["active"]
        ):
            return
        if not self.residency.should_promote(name):
            return
        self.retry_at[name] = time.monotonic() + self.policy["promotion_retry_seconds"]
        info = await m.inspect(name)
        if (
            info["worker_state"] != "ready"
            or info.get("invocation") != lease["id"]
            or info["device"] != "cpu"
        ):
            return
        if (
            self.leases.get(name) is not lease
            or name in m.transition
            or name in m.draining
            or self.handover_blocks_gpu()
            or m.metrics[name]["active"]
            or m.metrics[name]["queued"]
        ):
            return
        self.residency.reconsider.discard(name)
        self.residency.attempts[name] += 1
        last = self.last[name]
        result = await m.manage(
            {"target": name, "action": "promote", "expected_invocation": lease["id"]},
            automatic=True,
        )
        if self.leases.get(name) is not lease and name in self.leases:
            self.last[name] = last
        if result["code"]:
            self.residency.deferred[name] += 1
            if result["code"] == 75:
                self.residency.blocked[name] = lease["id"]
            self.reason[name] = (result.get("report") or {}).get(
                "reason", "GPU promotion deferred"
            )

    async def recover(self, name):
        # Only a service started by this scheduler can be recycled automatically.
        m = self.manager
        lease = self.leases.get(name)
        now = time.monotonic()
        if (
            not lease
            or name in m.transition
            or name in m.draining
            or m.metrics[name]["active"]
            or m.metrics[name]["queued"]
            or now < self.adaptive.probe_at.get(name, 0)
            or now - self.start_times.get(name, 0) < 90
            or self.adaptive.cooling(name)
        ):
            return
        self.adaptive.probe_at[name] = now + 10
        info = await m.inspect(name)
        if (
            self.leases.get(name) is not lease
            or m.metrics[name]["active"]
            or m.metrics[name]["queued"]
            or name in m.draining
        ):
            return
        if info["worker_state"] in ("offline", "failed"):
            m.operations.record(name, "manager", "worker_exit")
            self.adaptive.failed(name)
            self.changed(name, {}, False)
            return
        if (
            info["worker_state"] != "unreachable"
            or not info.get("invocation")
            or info["invocation"] != lease["id"]
            or m.workers[name]["adapter"] != "python"
        ):
            self.adaptive.misses[name] = 0
            return
        self.adaptive.misses[name] += 1
        if self.adaptive.misses[name] >= 3:
            self.adaptive.failed(name)
            m.operations.record(name, "manager", "unhealthy_recycle")
            await m.manage(
                {"target": name, "action": "stop", "expected_invocation": lease["id"]},
                automatic=True,
            )
            self.adaptive.misses[name] = 0

    async def preload(self, name):
        m = self.manager
        if (
            name not in self.lanes
            or name in self.leases
            or name in m.draining
            or m.transition
            or self.handover_blocks_gpu()
            or self.adaptive.cooling(name)
            or self.lanes[name].locked()
            or m.metrics[name]["queued"]
        ):
            return
        try:
            async with self.lanes[name]:
                info = await m.inspect(name)
                if (
                    info["worker_state"] != "offline"
                    or name in m.draining
                    or self.handover_blocks_gpu()
                ):
                    return
                m.startup.prefetch(name)
                # Use ordinary hardware guards. Speculation must never displace a worker.
                await m.manage(
                    {
                        "target": name,
                        "action": "start",
                        "device": "gpu",
                        "if_free": True,
                    },
                    automatic=True,
                )
        except Exception:
            logging.exception("Predictive start failed for %s", name)

    async def expire(self):
        await self.switch.check_pressure()
        if hasattr(self.manager, "frames"):
            self.manager.frames.expire()
        for n in list(self.leases):
            await self.recover(n)
            if n not in self.leases:
                continue
            if self.policy_queue.held(n):
                continue
            retention = self.idle_for(n)
            if self.leases[n]["device"] == "cpu" and retention <= 15:
                self.bulk_until.pop(n, None)
            if time.monotonic() - self.last[
                n
            ] >= retention and time.monotonic() >= self.bulk_until.get(n, 0):
                await self.release(n)
            elif (
                n in self.residency.reconsider
                and time.monotonic() >= self.retry_at.get(n, float("inf"))
                and self.manager.workers[n]["idle_seconds"]
                - (time.monotonic() - self.last[n])
                > 30
            ):
                await self.promote(n)
        await self.switch.idle()

    async def reaper(self, stop):
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), 2)
            except TimeoutError:
                try:
                    await self.expire()
                    await self.residency.save()
                    fleet = self.manager.fleet
                    if self.manager.metrics[fleet]["active"]:
                        sample = await self.manager.telemetry.native.read(
                            self.manager.http, self.manager.url(fleet)
                        )
                        self.usage.rates(fleet, sample)
                    await self.manager.operations.flush(
                        self.usage.report(self.manager.workers)
                    )
                except Exception:
                    logging.getLogger(__name__).exception(
                        "Checking idle workers failed"
                    )

    def chat_busy(self):
        m = self.manager
        return any(
            m.metrics[n]["active"] or n in m.transition
            for n, w in m.workers.items()
            if w["kind"] == "chat"
        )

    async def ready(self, name):
        m = self.manager
        worker = m.workers[name]
        started = False
        while True:
            if name in m.draining or (name in m.blocked and name not in self.releasing):
                raise Deferred(f"{name} is draining")
            if worker["kind"] == "transcription" and (
                self.switch.busy() or self.switch.lock.locked()
            ):
                if self.waiting.get(name) != "Waiting for interactive chat":
                    self.yields[name] += 1
                self.waiting[name] = "Waiting for interactive chat"
                await self.policy_queue.wait(0.1)
                continue
            if name in m.transition:
                await self.policy_queue.wait(0.15)
                continue
            info = await (
                m.status_read(name)
                if m.cfg.get("watch_systemd") and not started and name in self.leases
                else m.inspect(name)
            )
            state = info["worker_state"]
            if job := current_job.get():
                job["phase"] = info.get("stage") or self.waiting.get(name) or state
            if state == "ready" or (
                state == "unloaded" and worker["kind"] == "transcription"
            ):
                self.adaptive.misses[name] = 0
                if info.get("rgb_packet"):
                    self.adaptive.rgb.add(name)
                else:
                    self.adaptive.rgb.discard(name)
                build = info.get("build")
                if build and self.adaptive.builds.get(name) != build:
                    self.adaptive.builds[name] = build
                    self.adaptive.samples.pop(name, None)
                    self.peaks.pop(name, None)
                    self.residency.dirty = True
                    self.persist_peaks()
                return info["device"]
            if state in ("offline", "failed"):
                if name in self.leases and not started:
                    self.adaptive.failed(name)
                    m.operations.record(name, "manager", "worker_exit")
                    self.changed(name, {}, False)
                if self.adaptive.cooling(name):
                    raise Deferred(f"{name} startup paused after repeated failures")
                if started:
                    self.adaptive.failed(name)
                    m.operations.record(name, "manager", "startup_exit")
                    raise Deferred(f"{name} failed to start. Check aimgr status {name}")
                if worker["kind"] == "transcription":
                    # Do not repeatedly take the chat transition lock while Pi owns the card.
                    owner = await m.exclusive_owner(name)
                    if owner:
                        if owner in self.leases:
                            if not self.policy_queue.held(owner):
                                await self.background(self.release(owner))
                        elif m.workers[owner]["kind"] == "chat":
                            if await self.background(self.switch.borrow(owner)):
                                continue
                        self.waiting[name] = f"Waiting for {owner} to release the GPU"
                        await self.policy_queue.wait(1)
                        continue
                if (
                    worker["adapter"] == "python"
                    and name not in self.prefer_cpu
                    and job
                    and job.get("priority") == "background"
                    and time.monotonic() - self.usage.observed < 2.5
                ):
                    for victim in self.residency.victims(name, job.get("items", 1)):
                        if self.switch.busy() or self.policy_queue.held(victim):
                            break
                        await self.background(self.release(victim))
                if getattr(self, "writer", None):
                    await asyncio.shield(self.writer)
                if job:
                    previous_commit = job.get("committed", False)
                    job["committed"] = True
                    job["load_start"] = time.monotonic()
                result = await self.background(
                    m.manage(
                        {
                            "target": name,
                            "action": "start",
                            "if_free": True,
                            **(
                                {"device": "cpu"}
                                if worker["adapter"] == "python"
                                and (
                                    self.handover_blocks_gpu()
                                    or name in self.prefer_cpu
                                )
                                else {}
                            ),
                        },
                        automatic=True,
                    )
                )
                if result["code"] == 75:
                    if job:
                        job["committed"] = previous_commit
                    self.waiting[name] = (result.get("report") or {}).get(
                        "reason", "GPU busy"
                    )
                    if worker["kind"] == "transcription" and self.waiting[
                        name
                    ].startswith("R9700 needs"):
                        for peer, lease in list(self.leases.items()):
                            if (
                                lease["device"] == "gpu"
                                and m.workers[peer]["adapter"] == "python"
                                and not self.policy_queue.held(peer)
                            ):
                                await self.background(self.release(peer))
                                if peer not in self.leases:
                                    break
                    await self.policy_queue.wait(0.5)
                    continue
                if result["code"]:
                    self.adaptive.failed(name)
                    raise Deferred(result.get("error") or f"{name} start failed")
                started = True
            await self.policy_queue.wait(0.25)
