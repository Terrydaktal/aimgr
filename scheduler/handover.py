"""Borrow an idle chat GPU for Whisper. Only yield between complete requests."""

import asyncio
import time
from contextlib import asynccontextmanager
from residency import available_mib
from telemetry.usage import budgets


class Handover:
    def __init__(self, scheduler):
        self.s = scheduler
        self.m = scheduler.manager
        self.lock = asyncio.Lock()
        self.pending = 0
        self.prepared_until = 0.0
        self.running_gpu = {}
        self.parked = None
        self.last_chat = time.monotonic()
        self.reason = None
        self.retry = 0
        self.path = None
        self.suspended = None
        self.failed_park = None
        self.retry_empty = False
        self.pressure_retry = 0

    def restore(self, path):
        self.path = path.with_name("aimgr-return-worker")
        if self.path.exists():
            name = self.path.read_text().strip()
            if self.m.workers.get(name, {}).get("kind") == "chat":
                self.parked = name
                if name == self.m.fleet:
                    self.suspended = self.receipt()

    def receipt(self):
        if self.path:
            try:
                return self.path.with_name("aimgr-parked-fleet").read_text().strip()
            except FileNotFoundError:
                pass
        return None

    async def check_pressure(self):
        token = self.suspended
        name = self.parked
        if (
            not token
            or not name
            or self.lock.locked()
            or time.monotonic() < self.pressure_retry
        ):
            return
        if available_mib() >= self.s.policy["park_pressure_mib"]:
            return
        async with self.lock:
            self.pressure_retry = time.monotonic() + 10
            row = await self.m.inspect(name)
            if (
                self.receipt() != token
                or row.get("invocation") != token
                or row["worker_state"] != "suspended"
                or name in self.m.draining
                or row.get("waiting")
                or row.get("in_flight")
            ):
                return
            result = await self.m.manage(
                dict(action="stop", target=name, expected_invocation=token),
                automatic=True,
            )
            if not result["code"] and (result.get("report") or {}).get("stopped"):
                self.suspended = None
                self.reason = "Released parked chat under host memory pressure"
                self.s.notify()

    def remember(self, name):
        if self.path:
            if name is None:
                self.path.unlink(missing_ok=True)
            else:
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(name)
                tmp.replace(self.path)
        self.parked = name
        self.retry_empty = False
        self.suspended = None
        self.reason = None
        self.retry = 0

    def state(self):
        return {
            "return_worker": self.parked,
            "waiting_chat": self.pending,
            "background_gpu": next(iter(self.running_gpu), None),
            "background_workers": list(self.running_gpu),
            "reason": self.reason,
        }

    def busy(self):
        return (
            self.pending > 0
            or time.monotonic() < self.prepared_until
            or self.s.chat_busy()
        )

    def costs(self):
        base = self.s.policy.get("chat_idle_seconds", 30)
        return {
            n: dict(
                base_seconds=base,
                bulk_seconds=self.s.placement.borrow_after(n, base, True),
                samples=len(self.s.placement.chat_restore.get(n, ())),
            )
            for n, w in self.m.workers.items()
            if w["kind"] == "chat"
        }

    async def borrow(self, owner):
        """Recheck state after waiting. The engine closes admission before shutdown."""
        idle = self.s.policy.get("chat_idle_seconds")
        if idle is None or self.parked or self.busy() or time.monotonic() < self.retry:
            return
        from telemetry.operations import current_job

        job = current_job.get() or {}
        idle = self.s.placement.borrow_after(
            owner, idle, job.get("priority") in ("background", "maintenance")
        )
        if self.s.policy_queue.held(owner):
            return
        if time.monotonic() - self.last_chat < idle:
            return
        async with self.lock:
            if (
                self.parked
                or self.busy()
                or self.running_gpu
                or self.s.policy_queue.held(owner)
                or owner in self.m.draining
            ):
                return
            row = await self.m.inspect(owner)
            if (
                row["worker_state"] != "ready"
                or not row.get("invocation")
                or row.get("in_flight")
                or row.get("waiting")
                or self.busy()
                or self.s.policy_queue.held(owner)
                or owner in self.m.draining
                or time.monotonic() - self.last_chat < idle
            ):
                return
            # Persist intent before relinquishing ownership, including across manager restarts.
            if job:
                job["committed"] = True
            self.remember(owner)
            native = (
                owner == self.m.fleet
                and self.failed_park != row["invocation"]
                and self.s.policy.get("native_park")
                and self.m.cfg.get("watch_systemd")
                and available_mib() >= self.s.policy["park_min_available_mib"]
            )
            result = await self.m.manage(
                {
                    "action": "stop",
                    **({"suspend": True} if native else {}),
                    "target": owner,
                    "expected_invocation": row["invocation"],
                },
                automatic=True,
            )
            if not result["code"] and (result.get("report") or {}).get("suspended"):
                self.suspended = row["invocation"]
                self.reason = "Qwen4 suspended for transcription"
                self.s.notify()
                return True
            if result["code"] or not (result.get("report") or {}).get("stopped"):
                # An answer lease or a replacement invocation can veto the handover.
                after = await self.m.inspect(owner)
                if native:
                    self.failed_park = row["invocation"]
                if native and self.receipt() == row["invocation"]:
                    self.suspended = row["invocation"]
                elif after["worker_state"] not in (
                    "offline",
                    "unloading",
                    "unreachable",
                    "suspended",
                ):
                    self.remember(None)
                self.retry = time.monotonic() + 5
                self.m.operations.record(owner, "manager", "handover_deferred")
                self.reason = "Chat handover deferred by worker"
                return False
            return True

    def compatible(self, name):
        # Only resume the same parked process, never relax cold-start guards.
        if not self.suspended or name != self.m.fleet or self.retry_empty:
            return {}
        limits = budgets(self.m.workers, self.s.peaks)
        if name not in limits:
            return {}
        available = self.s.restore_capacity() - limits[name]
        keep = {}
        for worker, lease in sorted(
            self.s.leases.items(),
            key=lambda item: self.s.last.get(item[0], 0),
            reverse=True,
        ):
            if (
                lease["device"] == "gpu"
                and self.m.workers[worker].get("gpu_policy") == "opportunistic"
                and worker in limits
                and limits[worker] <= available
                and worker not in self.m.draining
            ):
                keep[worker] = lease["id"]
                available -= limits[worker]
        return keep

    async def resume(self, name):
        """Restore only the chat displaced by this scheduler. Never switch chat models."""
        async with self.lock:
            if self.parked != name:
                return True
            audio = self.m.cfg["audio"]
            if (
                name in self.m.draining
                or self.running_gpu
                or audio in self.m.transition
            ):
                return False
            keep = self.compatible(name)
            for worker, lease in list(self.s.leases.items()):
                if lease["device"] == "gpu" and worker not in keep:
                    await self.s.release(worker, recycle=True)
            if self.running_gpu or self.m.transition:
                return False
            owner = (
                await self.m.exclusive_owner(name, keep=keep)
                if keep
                else await self.m.exclusive_owner(name)
            )
            if owner:
                if self.m.workers[owner]["kind"] == "chat":
                    self.remember(None)
                self.reason = f"Waiting for {owner} to release the GPU"
                return False
            row = await self.m.inspect(name)
            if row["worker_state"] == "ready" and not (
                self.suspended and self.suspended == row.get("invocation")
            ):
                self.remember(None)
                return True
            if row["worker_state"] not in ("offline", "failed", "suspended", "ready"):
                return False
            started = time.monotonic()
            # if_free prevents a race with a user who has selected a different model.
            result = await self.m.manage(
                {
                    "target": name,
                    "action": "start",
                    "if_free": True,
                    **({"retain": keep} if keep else {}),
                },
                automatic=True,
            )
            if result["code"]:
                self.m.operations.record(name, "manager", "restore_deferred")
                if keep:
                    self.retry_empty = True
                self.reason = "Chat restore deferred"
                return False
            ok = await self.wait_ready(name)
            if ok and (result.get("report") or {}).get("state") == "starting":
                self.s.placement.chat_restore[name].append(
                    round(1000 * (time.monotonic() - started))
                )
                self.s.residency.dirty = True

            self.s.notify()
            return ok

    async def wait_ready(self, name):
        deadline = time.monotonic() + self.s.policy["queue_seconds"]
        while time.monotonic() < deadline and self.parked == name:
            row = await self.m.inspect(name)
            if row["worker_state"] == "ready":
                self.remember(None)
                self.last_chat = time.monotonic()
                return True
            if row["worker_state"] == "failed":
                break
            await self.s.policy_queue.wait(0.25)
        self.reason = "Waiting for chat readiness"
        return False

    async def idle(self):
        name = self.parked
        audio = self.m.cfg.get("audio")
        if (
            not name
            or self.lock.locked()
            or self.busy()
            or self.running_gpu
            or self.m.metrics[audio]["queued"]
            or audio in self.s.leases
            or time.monotonic()
            < max(
                self.retry,
                self.s.last.get(audio, 0) + self.s.policy.get("audio_gap_seconds", 20),
            )
        ):
            return
        self.retry = time.monotonic() + 5
        await self.resume(name)

    @asynccontextmanager
    async def interactive(self, name, *, prepare=False, deadline=None):
        self.pending += 1
        try:
            # Do not acquire the GPU lane here. A queued background job can be
            # holding it while waiting for us. Only wait for executing work.
            async with asyncio.timeout(
                deadline or self.s.policy.get("queue_seconds", 120)
            ):
                while self.running_gpu or self.lock.locked():
                    await self.s.policy_queue.wait(0.05)
                while self.parked == name:
                    if await self.s.background(self.resume(name)):
                        break
                    await self.s.policy_queue.wait(0.25)
            # Pi does health and answer-lease checks between preparation and
            # submission. Hold the next GPU slot briefly across that gap.
            self.prepared_until = time.monotonic() + 2 if prepare else 0.0
            yield
        finally:
            self.pending -= 1
            if not self.pending:
                self.s.residency.opportunities()
            self.s.notify()
            self.last_chat = time.monotonic()
