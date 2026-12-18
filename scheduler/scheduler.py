"""Bounded background work, device admission and ownership of on-demand units."""

import asyncio
import json
import logging
import time
from collections import Counter
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from handover import Handover
from telemetry.usage import Usage, budgets, read_peaks


class Deferred(Exception):
    def __init__(self, message, status=503):
        super().__init__(message)
        self.status = status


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


class Scheduler:
    def __init__(self, manager):
        self.manager = manager
        self.policy = manager.cfg.get("scheduler", {})
        self.lanes = {
            n: asyncio.Lock() for n, w in manager.workers.items() if "idle_seconds" in w
        }
        self.gpu = asyncio.Lock()
        self.foreground = {}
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
        self.switch = Handover(self)
        self.usage = Usage()
        self.peaks = {}
        self.peak_path = None
        self.revisions = Counter()

    def restore(self, path):
        # XDG_RUNTIME_DIR survives a manager restart but not a reboot.
        self.path = path
        self.switch.restore(path)
        self.peak_path = path.with_name("aimgr-worker-peaks.json")
        self.peaks = read_peaks(self.manager.workers, self.peak_path)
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
        changed = False
        for name, value in (vram or {}).items():
            if self.manager.workers[name].get("budget_mib") and value > self.peaks.get(
                name, 0
            ):
                self.peaks[name] = value
                changed = True
        if changed and self.peak_path:
            tmp = self.peak_path.with_suffix(".tmp")
            try:
                tmp.write_text(
                    json.dumps(
                        {
                            n: {"model": self.manager.workers[n]["model"], "bytes": b}
                            for n, b in self.peaks.items()
                        }
                    )
                )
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
        self.reason[name] = report.get("fallback_reason")
        self.save()

    def breakdown(self, name):
        if name not in self.clients:
            return {}
        return {
            "clients": {k: dict(v) for k, v in self.clients[name].items()},
            "waiting_for": self.waiting.get(name),
            "chat_yields": self.yields[name],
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
            result["measured_peak_bytes"] = self.peaks.get(name)
        if time.monotonic() - self.usage.observed < 2.5:
            result["resident_gpu_bytes"] = self.usage.vram.get(name)
        if name in self.leases and not stats["queued"] and not stats["active"]:
            result["idle_remaining_seconds"] = max(
                0,
                round(
                    max(
                        self.last[name] + self.manager.workers[name]["idle_seconds"],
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

    async def promote(self, name):
        m = self.manager
        lease = self.leases.get(name)
        if (
            not lease
            or m.workers[name].get("cpu_only")
            or lease["device"] != "cpu"
            or self.switch.busy()
            or self.switch.parked
            or self.gpu.locked()
        ):
            return
        if (
            name in m.transition
            or name in m.draining
            or m.metrics[name]["queued"]
            or m.metrics[name]["active"]
        ):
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
            or self.switch.busy()
            or self.switch.parked
            or m.metrics[name]["active"]
            or m.metrics[name]["queued"]
        ):
            return
        last = self.last[name]
        result = await m.manage(
            {"target": name, "action": "promote", "expected_invocation": lease["id"]},
            automatic=True,
        )
        if self.leases.get(name) is not lease and name in self.leases:
            self.last[name] = last
        if result["code"]:
            self.reason[name] = (result.get("report") or {}).get(
                "reason", "GPU promotion deferred"
            )

    async def expire(self):
        if hasattr(self.manager, "frames"):
            self.manager.frames.expire()
        for n in list(self.leases):
            if time.monotonic() - self.last[n] >= self.manager.workers[n][
                "idle_seconds"
            ] and time.monotonic() >= self.bulk_until.get(n, 0):
                await self.release(n)
            elif (
                time.monotonic() >= self.retry_at.get(n, float("inf"))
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
                await asyncio.sleep(0.1)
                continue
            if name in m.transition:
                await asyncio.sleep(0.15)
                continue
            info = await m.inspect(name)
            state = info["worker_state"]
            if state == "ready" or (
                state == "unloaded" and worker["kind"] == "transcription"
            ):
                return info["device"]
            if state in ("offline", "failed"):
                if started:
                    raise Deferred(f"{name} failed to start. Check aimgr status {name}")
                if worker["kind"] == "transcription":
                    # Do not repeatedly take the chat transition lock while Pi owns the card.
                    owner = await m.exclusive_owner(name)
                    if owner:
                        if owner in self.leases:
                            await self.background(self.release(owner))
                        elif m.workers[owner]["kind"] == "chat":
                            await self.background(self.switch.borrow(owner))
                        self.waiting[name] = f"Waiting for {owner} to release the GPU"
                        await asyncio.sleep(1)
                        continue
                result = await self.background(
                    m.manage(
                        {
                            "target": name,
                            "action": "start",
                            "if_free": True,
                            **(
                                {"device": "cpu"}
                                if worker["adapter"] == "python"
                                and (self.switch.parked or self.switch.busy())
                                else {}
                            ),
                        },
                        automatic=True,
                    )
                )
                if result["code"] == 75:
                    self.waiting[name] = (result.get("report") or {}).get(
                        "reason", "GPU busy"
                    )
                    await asyncio.sleep(0.5)
                    continue
                if result["code"]:
                    raise Deferred(result.get("error") or f"{name} start failed")
                started = True
            await asyncio.sleep(0.25)

    @asynccontextmanager
    async def slot(self, lock, bulk):
        # Interactive requests may pass queued bulk jobs, never interrupt active
        # inference. Bound preference so a stream of queries cannot starve indexing.
        start = time.monotonic()
        if not bulk:
            self.foreground[lock] = self.foreground.get(lock, 0) + 1
        try:
            while True:
                if (
                    not bulk
                    or time.monotonic() - start >= 2
                    or not self.foreground.get(lock)
                ):
                    await lock.acquire()
                    if (
                        not bulk
                        or time.monotonic() - start >= 2
                        or not self.foreground.get(lock)
                    ):
                        break
                    lock.release()
                await asyncio.sleep(0.01)
        finally:
            if not bulk:
                self.foreground[lock] -= 1
        try:
            yield
        finally:
            lock.release()

    @asynccontextmanager
    async def admit(self, name, request):
        m = self.manager
        stats = m.metrics[name]
        # One hour of mono 16 kHz FLAC can exceed 64 MiB. All reservations
        # still count towards the global background buffer budget.
        if m.workers[name]["adapter"] == "python":
            limit = 16 * 2**20
        elif request.path == "/transcribe_batch":
            limit = 48 * 2**20
        else:
            limit = (
                128 * 2**20 if request.path == "/transcribe_segments" else 64 * 2**20
            )
        size = request.content_length
        if size is not None and size > limit:
            raise Deferred("Input too large", 413)
        reserve = size if size is not None else limit
        batch = request.path.startswith("/v1/vision/") and request.path.endswith(
            "/batch"
        )
        bulk = request.headers.get("X-Aimgr-Profile") == "bulk"
        if batch:
            reserve, limit = limit, 64000
            if size is not None and size > limit:
                raise Deferred("Batch metadata too large", 413)
        if (
            stats["queued"] >= self.policy["max_pending"]
            or self.buffered + reserve > self.policy["buffer_mib"] * 2**20
        ):
            stats["rejected"] += 1
            raise Deferred("Background queue full", 429)
        # Advisory attribution only. Never use client labels for priority,
        # authorisation or placement, or retain arbitrary request headers.
        label = request.headers.get("X-Aimgr-Client")
        if label not in {"diarise", "tgbackman", "iris"}:
            label = "other"
        client = self.clients[name].setdefault(
            label, {"active": 0, "queued": 0, "requests": 0}
        )
        client["queued"] += 1
        self.buffered += reserve
        stats["queued"] += 1
        pending = True
        start = time.monotonic()
        try:
            async with AsyncExitStack() as stack:
                try:
                    async with asyncio.timeout(self.policy["queue_seconds"]):
                        body = bytearray()
                        async for chunk in request.content.iter_chunked(65536):
                            if len(body) + len(chunk) > limit:
                                raise Deferred("Input too large", 413)
                            body.extend(chunk)
                        if not body:
                            raise Deferred("Empty input", 400)
                        if batch:
                            body = m.frames.resolve(body)
                        await stack.enter_async_context(
                            self.slot(self.lanes[name], bulk)
                        )
                        stack.callback(self.waiting.pop, name, None)
                        while True:
                            device = await self.ready(name)
                            if device != "gpu":
                                break
                            revision = self.revisions[name]
                            self.waiting[name] = "Waiting for GPU slot"
                            async with AsyncExitStack() as slot:
                                await slot.enter_async_context(
                                    self.slot(self.gpu, bulk)
                                )
                                while self.switch.busy() or self.switch.lock.locked():
                                    if (
                                        self.waiting.get(name)
                                        != "Waiting for chat to finish"
                                    ):
                                        self.yields[name] += 1
                                    self.waiting[name] = "Waiting for chat to finish"
                                    if name in m.draining:
                                        raise Deferred(f"{name} is draining")
                                    await asyncio.sleep(0.1)
                                # A queued job may have yielded its worker for chat.
                                if (
                                    revision != self.revisions[name]
                                    or name in m.transition
                                ):
                                    continue
                                self.switch.running_gpu = name
                                stack.push_async_exit(slot.pop_all())
                                stack.callback(
                                    setattr, self.switch, "running_gpu", None
                                )
                                break
                except TimeoutError as exc:
                    stats["timeouts"] += 1
                    raise Deferred(
                        f"{name} queue timed out. {self.waiting.get(name) or 'Worker busy or loading'}"
                    ) from exc
                if name in m.draining or name in m.blocked or name in m.transition:
                    raise Deferred(f"{name} is changing state")
                self.waiting.pop(name, None)
                stats["queued"] -= 1
                client["queued"] -= 1
                client["active"] += 1
                client["requests"] += 1
                pending = False
                if bulk and m.workers[name]["adapter"] == "python":
                    self.bulk_until[name] = time.monotonic() + 240
                stats["last_wait_ms"] = round((time.monotonic() - start) * 1000)
                with self.usage.request(name, label, device):
                    yield body
        finally:
            self.buffered -= reserve
            if pending:
                stats["queued"] -= 1
                client["queued"] -= 1
            else:
                client["active"] -= 1
            self.last[name] = time.monotonic()
