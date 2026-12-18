"""Time-bounded advisory reservations, queue policy and event-driven wakeups."""

import asyncio
import secrets
import time
from contextlib import asynccontextmanager

CLASSES = ("interactive", "user", "background", "maintenance")


def profile(request):
    label = request.headers.get(
        "X-Aimgr-Profile",
        "background" if request.path == "/v1/transcription/batch" else "user",
    )
    return "background" if label == "bulk" else label if label in CLASSES else "user"


def seconds(request, maximum):
    val = request.headers.get("X-Aimgr-Deadline-Ms")
    if val is None:
        return maximum
    if not val.isascii() or not val.isdigit() or len(val) > 9 or int(val) < 1:
        from aiohttp import web

        raise web.HTTPBadRequest(text="Invalid admission deadline")
    return min(maximum, int(val) / 1000)


class Policy:
    def __init__(self):
        self.change = asyncio.Event()
        self.reserved = {}
        self.waiters = {}
        self.serial = 0
        self.last = {}

    def notify(self):
        event, self.change = self.change, asyncio.Event()
        event.set()

    async def wait(self, timeout):
        try:
            async with asyncio.timeout(timeout):
                await self.change.wait()
        except TimeoutError:
            pass

    def reservations(self):
        now = time.monotonic()
        self.reserved = {k: v for k, v in self.reserved.items() if v[1] > now}
        return [
            dict(worker=n, remaining_ms=round((end - now) * 1000))
            for n, end in self.reserved.values()
        ]

    def reserve(self, name, ttl):
        self.reservations()
        if type(ttl) is not int or not 1 <= ttl <= 30:
            raise ValueError("Reservation duration must be 1 to 30 seconds")
        if any(n == name for n, _ in self.reserved.values()):
            raise ValueError("Worker already reserved")
        token = secrets.token_urlsafe(24)
        self.reserved[token] = (name, time.monotonic() + ttl)
        self.notify()
        return token

    def held(self, name):
        return any(row["worker"] == name for row in self.reservations())

    def rank(self, lock, ticket, now):
        index, created, priority, client, deadline = ticket
        age = now - created
        # Age into FIFO even under a continuous stream of interactive work.
        if age >= 2:
            return (-1, created, index)
        return (priority, client == self.last.get(lock), deadline, index)

    @asynccontextmanager
    async def slot(self, lock, kind, client, deadline, reservation, name, job):
        self.serial += 1
        reserved = self.reserved.get(reservation)
        boost = reserved and reserved[0] == name and reserved[1] > time.monotonic()
        ticket = (
            self.serial,
            time.monotonic(),
            max(0, CLASSES.index(kind) - int(bool(boost))),
            client,
            deadline,
        )
        group = self.waiters.setdefault(lock, [])
        group.append(ticket)
        self.notify()
        try:
            while True:
                now = time.monotonic()
                order = sorted(group, key=lambda t: self.rank(lock, t, now))
                job["position"] = order.index(ticket) + 1
                job["reason"] = "occupied" if lock.locked() else "higher ranked request"
                if order[0] == ticket and not lock.locked():
                    await lock.acquire()
                    self.last[lock] = client
                    break
                await self.wait(0.5)
        finally:
            job.pop("position", None)
            job.pop("reason", None)
            group.remove(ticket)
            self.notify()
        try:
            yield
        finally:
            lock.release()
            self.notify()
