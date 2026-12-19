"""Bounded, revision-specific cost samples and device residency decisions."""

import asyncio
import hashlib
import json
import logging
import math
import os
import time
from collections import Counter, defaultdict, deque
from statistics import median
from telemetry.usage import budgets

MIB = 1 << 20


def available_mib():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def numbers(values):
    if not isinstance(values, list):
        return []
    return [
        v
        for v in values[-40:]
        if type(v) in (int, float) and 0 < v <= 3600000 and math.isfinite(v)
    ]


def publish(path, content):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, allow_nan=False))
    os.replace(tmp, path)


class Residency:
    def __init__(self, scheduler):
        self.s = scheduler
        self.cost = scheduler.placement
        self.path = None
        self.revisions = {}
        self.history = defaultdict(lambda: deque(maxlen=12))
        self.timings = defaultdict(lambda: deque(maxlen=12))
        self.free = None
        self.dirty = False
        self.last_write = 0
        self.reconsider = set()
        self.attempts = Counter()
        self.deferred = Counter()
        self.suppressed = Counter()
        self.demand = defaultdict(lambda: deque(maxlen=128))
        self.last_capacity = {}
        self.blocked = {}
        self.details = {}
        self.unload = defaultdict(lambda: deque(maxlen=12))

    def bind(self, path):
        self.path = path
        m = self.s.manager
        for name, worker in m.workers.items():
            version = [
                worker,
                m.identities.get(name),
                m.cfg.get("gpu", {}),
                m.cfg["contract"].get("data_abi") if name == m.legacy else None,
            ]
            self.revisions[name] = hashlib.sha256(
                json.dumps(version, sort_keys=True).encode()
            ).hexdigest()
        try:
            if path.stat().st_size > 2**20:
                return
            data = json.loads(path.read_text())
            for name, rev in self.revisions.items():
                row = data.get(name, {})
                if row.get("revision") != rev:
                    continue
                # Only learning data survives a reboot. Leases and active requests
                # always belong to this boot. The revision includes worker identity.
                peak = row.get("peak_bytes")
                if type(peak) is int and 0 < peak <= 2**40:
                    self.s.peaks[name] = peak
                    build = row.get("peak_build")
                    shapes = row.get("peak_shapes")
                    if isinstance(build, str) and build and isinstance(shapes, dict):
                        self.s.adaptive.builds[name] = build
                        self.s.adaptive.samples[name] = {
                            k: v
                            for k, v in list(shapes.items())[:256]
                            if len(k) < 48 and type(v) is int and 0 < v <= peak
                        }
                phases = row.get("startup")
                if (
                    isinstance(phases, dict)
                    and phases
                    and len(phases) <= 32
                    and all(
                        isinstance(k, str)
                        and len(k) <= 48
                        and (k.endswith("_ms") or k == "timestamp")
                        and type(v) is int
                        and 0 <= v <= 2**40
                        for k, v in phases.items()
                    )
                ):
                    m.startup.last[name] = phases
                for device in ("cpu", "gpu"):
                    for field in ("load", "unit"):
                        self.cost.samples[name, device, field].extend(
                            numbers(row.get(device + "_" + field))
                        )
                self.cost.chat_restore[name].extend(numbers(row.get("restore")))
                self.unload[name].extend(numbers(row.get("unload")))
                self.history[name].extend(numbers(row.get("gaps")))
                for target, count in row.get("next", {}).items():
                    if (
                        target in self.s.lanes
                        and type(count) == int
                        and 0 < count < 1000000
                    ):
                        self.cost.sequences[name][target] = count
                for shape, width in row.get("limits", {}).items():
                    if (
                        isinstance(shape, str)
                        and len(shape) < 48
                        and type(width) == int
                        and 1 <= width <= 32
                    ):
                        self.cost.caps[name, shape] = width
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError, TypeError, RecursionError):
            logging.warning("Ignoring unreadable scheduling estimates")

    def snapshot(self):
        result = {}
        for name, rev in self.revisions.items():
            row = result[name] = dict(
                revision=rev,
                peak_bytes=self.s.peaks.get(name),
                peak_build=self.s.adaptive.builds.get(name),
                peak_shapes=dict(self.s.adaptive.samples.get(name, {})),
                startup=self.s.manager.startup.last.get(name),
                restore=list(self.cost.chat_restore[name]),
                gaps=list(self.history[name]),
                unload=list(self.unload[name]),
                next=dict(self.cost.sequences[name]),
                limits={
                    shape: width
                    for (worker, shape), width in self.cost.caps.items()
                    if worker == name
                },
            )
            for device in ("cpu", "gpu"):
                for field in ("load", "unit"):
                    row[device + "_" + field] = list(
                        self.cost.samples[name, device, field]
                    )
        return result

    async def save(self, force=False):
        if (
            not self.path
            or not self.dirty
            or not force
            and time.monotonic() - self.last_write < 15
        ):
            return
        self.dirty = False
        self.last_write = time.monotonic()
        try:
            await asyncio.to_thread(publish, self.path, self.snapshot())
        except OSError:
            self.dirty = True
            logging.warning("Scheduling estimates could not be saved")

    def observe(self, name, device, count, bulk):
        now = time.monotonic()
        demand = self.demand[name]
        if demand:
            self.history[name].append(round((now - demand[-1][0]) * 1000, 2))
        demand.append((now, count, bulk))
        self.dirty = True
        if device == "cpu" and bulk:
            self.reconsider.add(name)

    def record(self, name, action, elapsed, report):
        self.timings[name].append(
            dict(
                action="park"
                if report.get("suspended")
                else "restore"
                if report.get("restored")
                else action,
                ms=elapsed,
                time=int(time.time()),
            )
        )
        if action in ("stop", "unload") and elapsed > 0:
            self.unload[name].append(elapsed)
        if (
            name in (self.s.manager.legacy, self.s.manager.fleet)
            and action in ("start", "load", "handoff")
            and elapsed > 1000
            and report.get("state") != "starting"
        ):
            # Explicit switches include outgoing shutdown. Keep this estimate
            # separate from an inference time and bound its influence on waits.
            self.cost.chat_restore[name].append(elapsed)
        self.dirty = True

    def capacity(self, free):
        self.free = free
        for name, limit in budgets(self.s.manager.workers, self.s.peaks).items():
            fits = free >= self.s.manager.cfg["gpu"]["headroom_mib"] + limit
            if self.last_capacity.get(name) is False and fits:
                self.blocked.pop(name, None)
                self.reconsider.add(name)
                self.s.notify()
            self.last_capacity[name] = fits

    def opportunities(self, *, released=False):
        if released:
            self.blocked.clear()
        self.reconsider.update(
            n for n, lease in self.s.leases.items() if lease["device"] == "cpu"
        )

    def should_promote(self, name):
        # A timer only bounds frequency. A new signal and enough useful work
        # to repay the transition are both required.
        if name not in self.reconsider:
            return False
        if name in self.blocked and self.blocked[name] == self.s.leases.get(
            name, {}
        ).get("id"):
            self.reconsider.discard(name)
            self.suppressed[name] += 1
            return False
        now = time.monotonic()
        demand = sum(
            k for stamp, k, bulk in self.demand[name] if bulk and now - stamp < 30
        )
        cpu = self.cost.estimate(name, "cpu", demand, True)
        gpu = self.cost.estimate(name, "gpu", demand)
        switch = median(self.unload[name] or [500])
        worthwhile = (
            cpu > 1.2 * (gpu + switch)
            if cpu is not None and gpu is not None
            else demand >= 32
        )
        self.details[name] = dict(
            recent_bulk_items=demand, cpu_ms=cpu, gpu_ms=gpu, worthwhile=worthwhile
        )
        if not worthwhile or not self.last_capacity.get(name, True):
            self.suppressed[name] += 1
            self.reconsider.discard(name)
            return False
        return True

    def retention(self, name, base):
        lease = self.s.leases.get(name, {})
        if (
            lease.get("device") == "cpu"
            and self.s.manager.workers[name]["adapter"] == "python"
        ):
            # Keep imported libraries and CPU weights hot across indexing gaps.
            room = available_mib()
            if room >= 12288:
                return max(base, 900 if name == "minilm" else 480)
            if room < 6144:
                return min(base, 15)
        gaps = self.history[name]
        if name == "whisper" and self.s.switch.parked and len(gaps) >= 3:
            # One window for a burst, then return the card. A prompt interrupts
            # this immediately at the next safe boundary.
            cost = median(self.cost.chat_restore[self.s.switch.parked] or [0]) / 1000
            return min(base, max(20, round(2 * median(gaps) / 1000 + min(cost, 60))))
        return base

    def victims(self, target, items):
        s = self.s
        if self.free is None or s.switch.busy() or s.switch.parked or s.gpu.locked():
            return []
        limits = budgets(s.manager.workers, s.peaks)
        missing = (
            s.manager.cfg["gpu"]["headroom_mib"] + limits.get(target, 0) - self.free
        )
        if missing <= 0:
            return []
        cpu = self.cost.estimate(target, "cpu", items)
        gpu = self.cost.estimate(target, "gpu", items)
        if cpu is None or gpu is None or cpu <= gpu:
            return []
        now = time.monotonic()
        candidates = []
        for name, lease in s.leases.items():
            if (
                name == target
                or s.manager.workers[name]["adapter"] != "python"
                or lease["device"] != "gpu"
                or name not in limits
                or s.policy_queue.held(name)
            ):
                continue
            vram = s.usage.vram.get(name, 0) // MIB
            if (
                not vram
                or s.lanes[name].locked()
                or s.manager.metrics[name]["queued"]
                or s.manager.metrics[name]["active"]
            ):
                continue
            age = now - s.last[name]
            if age < 15:
                continue
            loads = self.cost.samples[name, "gpu", "load"]
            if not loads:
                continue
            gap = median(self.history[name] or [30000]) / 1000
            penalty = median(self.unload[name] or [700]) + median(loads) * min(
                1, gap / age
            )
            candidates.append((penalty / vram, name, vram, penalty))
        chosen = []
        budget = cpu - gpu
        for _, name, vram, penalty in sorted(candidates):
            budget -= penalty
            if budget <= 0:
                return []
            chosen.append(name)
            missing -= vram
            if missing <= 0:
                return chosen
        return []

    def report(self):
        return dict(
            free_mib=self.free,
            promotions=dict(
                attempts=dict(self.attempts),
                deferred=dict(self.deferred),
                suppressed=dict(self.suppressed),
                estimates=self.details,
            ),
            lifecycle={k: list(v) for k, v in self.timings.items()},
            automatic={
                name: dict(
                    device=row["device"], retention_seconds=self.s.idle_for(name)
                )
                for name, row in self.s.leases.items()
            },
        )
