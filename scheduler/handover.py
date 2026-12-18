"""Borrow an idle chat GPU for Whisper. Only yield between complete requests."""

import asyncio
import time
from contextlib import asynccontextmanager


class Handover:
    def __init__(self, scheduler):
        self.s = scheduler
        self.m = scheduler.manager
        self.lock = asyncio.Lock()
        self.pending = 0
        self.prepared_until = 0.0
        self.running_gpu = None
        self.parked = None
        self.last_chat = time.monotonic()
        self.reason = None
        self.retry = 0
        self.path = None

    def restore(self, path):
        self.path = path.with_name("aimgr-return-worker")
        if self.path.exists():
            name = self.path.read_text().strip()
            if self.m.workers.get(name, {}).get("kind") == "chat":
                self.parked = name

    def remember(self, name):
        if self.path:
            if name is None:
                self.path.unlink(missing_ok=True)
            else:
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(name)
                tmp.replace(self.path)
        self.parked = name
        self.reason = None
        self.retry = 0

    def state(self):
        return {
            "return_worker": self.parked,
            "waiting_chat": self.pending,
            "background_gpu": self.running_gpu,
            "reason": self.reason,
        }

    def busy(self):
        return (
            self.pending > 0
            or time.monotonic() < self.prepared_until
            or self.s.chat_busy()
        )

    async def borrow(self, owner):
        """Recheck state after waiting. The engine closes admission before shutdown."""
        idle = self.s.policy.get("chat_idle_seconds")
        if idle is None or self.parked or self.busy() or time.monotonic() < self.retry:
            return
        if time.monotonic() - self.last_chat < idle:
            return
        async with self.lock:
            if (
                self.parked
                or self.busy()
                or self.running_gpu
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
                or owner in self.m.draining
                or time.monotonic() - self.last_chat < idle
            ):
                return
            # Persist intent before relinquishing ownership, including across manager restarts.
            self.remember(owner)
            result = await self.m.manage(
                {
                    "action": "stop",
                    "target": owner,
                    "expected_invocation": row["invocation"],
                },
                automatic=True,
            )
            if result["code"] or not (result.get("report") or {}).get("stopped"):
                # An answer lease or a replacement invocation can veto the handover.
                after = await self.m.inspect(owner)
                if after["worker_state"] not in ("offline", "unloading", "unreachable"):
                    self.remember(None)
                self.retry = time.monotonic() + 5
                self.m.operations.record(owner, "manager", "handover_deferred")
                self.reason = "Chat handover deferred by worker"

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
            for worker, lease in list(self.s.leases.items()):
                if lease["device"] == "gpu":
                    await self.s.release(worker, recycle=True)
            if self.running_gpu or self.m.transition:
                return False
            owner = await self.m.exclusive_owner(name)
            if owner:
                if self.m.workers[owner]["kind"] == "chat":
                    self.remember(None)
                self.reason = f"Waiting for {owner} to release the GPU"
                return False
            row = await self.m.inspect(name)
            if row["worker_state"] == "ready":
                self.remember(None)
                return True
            if row["worker_state"] not in ("offline", "failed"):
                return False
            # if_free prevents a race with a user who has selected a different model.
            result = await self.m.manage(
                {"target": name, "action": "start", "if_free": True}, automatic=True
            )
            if result["code"]:
                self.m.operations.record(name, "manager", "restore_deferred")
                self.reason = "Chat restore deferred"
                return False
            return await self.wait_ready(name)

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
            await asyncio.sleep(0.25)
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
    async def interactive(self, name, *, prepare=False):
        self.pending += 1
        try:
            # Do not acquire the GPU lane here. A queued background job can be
            # holding it while waiting for us. Only wait for executing work.
            async with asyncio.timeout(self.s.policy.get("queue_seconds", 120)):
                while self.running_gpu or self.lock.locked():
                    await asyncio.sleep(0.05)
                while self.parked == name:
                    if await self.s.background(self.resume(name)):
                        break
                    await asyncio.sleep(0.25)
            # Pi does health and answer-lease checks between preparation and
            # submission. Hold the next GPU slot briefly across that gap.
            self.prepared_until = time.monotonic() + 2 if prepare else 0.0
            yield
        finally:
            self.pending -= 1
            self.last_chat = time.monotonic()
