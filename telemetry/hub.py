"""Multiplex current readings without queueing old samples behind slow clients."""

import asyncio
import json
import logging
import time
from contextlib import suppress
from pathlib import Path

from aiohttp import web
from . import cache
from .hardware import Sensors
from .history import History
from .inference import NativeStats
from .usage import resident

LOG = logging.getLogger(__name__)
SCHEMA = "urn:aimgr:telemetry:v1"


def archive_uses_gpu(pid, proc=Path("/proc")):
    """Detect legacy archive workers still holding ROCm outside the manager."""
    children = proc / str(pid) / "task" / str(pid) / "children"
    for child in children.read_text().split():
        for fd in (proc / child / "fd").iterdir():
            with suppress(FileNotFoundError):
                if str(fd.readlink()) == "/dev/kfd":
                    return True
    return False


class Hub:
    def __init__(self, manager):
        self.manager = manager
        self.samples = {}
        self.listeners = set()
        self.closing = False
        self.demand = asyncio.Event()
        self.native = NativeStats()
        self.history_active = False
        self.slow = {}
        self.worker_probe = None

    @staticmethod
    def public_worker(info):
        # Never expose unit names, paths, model arguments or diagnostic text.
        fields = (
            "kind",
            "device",
            "state",
            "worker_state",
            "in_flight",
            "resident_gpu_bytes",
            "executing_gpu",
            "waiting",
            "build",
            "engine_version",
            "config_fingerprint",
            "model_revision",
            "loading_ms",
        )
        if not isinstance(info, dict):
            return {"state": "unreachable"}
        return {key: info[key] for key in fields if key in info}

    async def worker_status(self):
        # Only explicit status requests need systemd and worker probes. Share
        # concurrent lookups without making the sensor stream poll services.
        if self.worker_probe is None or self.worker_probe.done():
            self.worker_probe = asyncio.create_task(self._inspect_workers())
        return await asyncio.shield(self.worker_probe)

    async def _inspect_workers(self):
        mgr = self.manager
        results = await asyncio.gather(
            *(getattr(mgr, "status_read", mgr.inspect)(name) for name in mgr.workers),
            mgr.unit_info("diarise-archive.service"),
            return_exceptions=True,
        )
        rows = {
            name: self.public_worker(info) for name, info in zip(mgr.workers, results)
        }
        archive = results[-1]
        if isinstance(archive, dict) and archive.get("ActiveState") == "active":
            try:
                if await asyncio.to_thread(archive_uses_gpu, int(archive["MainPID"])):
                    rows["diarise-archive"] = dict(
                        kind="transcription", device="gpu", state="generating"
                    )
            except (OSError, KeyError, ValueError):
                rows["diarise-archive"] = {"state": "unreachable"}
        return rows

    def publish(self, kind, value):
        if kind == "hardware" and value:
            if "gfx_clock_mhz" in value:
                self.slow = {
                    k: value[k]
                    for k in (
                        "gfx_clock_mhz",
                        "memory_clock_mhz",
                        "socket_power_w",
                        "memory_c",
                    )
                }
            value = {**self.slow, **value}
        if kind == "cache" and self.latest(kind) == value:
            if value is not None:
                self.samples[kind] = (time.monotonic(), self.samples[kind][1])
            elif kind in self.samples and self.samples[kind][1] is not None:
                self.samples[kind] = (time.monotonic(), None)
                for waiter in self.listeners:
                    waiter.set()
            return
        self.samples[kind] = (time.monotonic(), value)
        for waiter in self.listeners:
            waiter.set()

    def latest(self, kind):
        sample = self.samples.get(kind)
        return sample[1] if sample and time.monotonic() - sample[0] < 2.5 else None

    async def hardware(self, device):
        history = History(device)
        try:
            while True:
                try:
                    history.claim()
                    reader = Sensors(device)
                    slow = 0
                    while True:
                        start = time.monotonic()
                        full = start >= slow
                        sample, row = await asyncio.to_thread(reader.read, full)
                        self.publish("hardware", sample)
                        vram = None
                        if row and row.get("kfd_scan_complete"):
                            vram = await asyncio.to_thread(
                                resident, self.manager.workers, row.get("kfd_clients")
                            )
                        self.manager.scheduler.observe(sample, vram)
                        if full:
                            await asyncio.to_thread(history.append, row)
                            self.history_active = True
                            slow = start + 0.99
                        await asyncio.sleep(
                            max(
                                0.01,
                                (0.25 if self.listeners else 1.0)
                                - (time.monotonic() - start),
                            )
                        )
                except (OSError, ValueError, KeyError) as exc:
                    self.history_active = False
                    history.close()
                    LOG.warning("GPU sampler unavailable: %s", exc)
                    await asyncio.sleep(5)
        finally:
            history.close()

    async def residency(self, contract):
        while True:
            await self.demand.wait()
            process = asyncio.create_task(cache.observe(contract, self.publish))
            try:
                while self.listeners and not process.done():
                    await asyncio.wait([process], timeout=1)
                if process.done():
                    await process
            except (OSError, ValueError) as exc:
                LOG.warning("Cache monitor unavailable: %s", exc)
            finally:
                process.cancel()
                await asyncio.gather(process, return_exceptions=True)
                self.publish("cache", None)
            await asyncio.sleep(1)

    async def lifecycle(self, app):
        cfg = self.manager.cfg
        tasks = []
        if cfg.get("gpu", {}).get("sysfs"):
            tasks.append(asyncio.create_task(self.hardware(cfg["gpu"]["sysfs"])))
        if cfg.get("contract", {}).get("cache_root"):
            tasks.append(asyncio.create_task(self.residency(cfg["contract"])))
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def snapshot(self, names):
        mgr = self.manager
        result = {
            "schema": SCHEMA,
            "observed_at_ms": time.time_ns() // 1000000,
            "hardware": self.latest("hardware"),
            "history_active": self.history_active,
            "usage": mgr.scheduler.usage.report(names),
            "handover": mgr.scheduler.switch.state(),
            "subscribers": len(self.listeners),
            "workers": {
                n: {**mgr.metrics[n], **mgr.scheduler.breakdown(n)} for n in names
            },
            "transition": dict(mgr.transition),
            "draining": sorted(mgr.draining),
        }
        if mgr.fleet in names:
            result["inference"] = await self.native.read(mgr.http, mgr.url(mgr.fleet))
        if mgr.legacy in names:
            data = self.latest("cache")
            coverage = data and data.get("coverage")
            result["cache"] = (
                {"tracked_chats": len(coverage["chats"])}
                if isinstance(coverage, dict)
                and isinstance(coverage.get("chats"), list)
                else None
            )
        return result

    async def shutdown(self, app):
        self.closing = True
        for waiter in self.listeners:
            waiter.set()

    async def stream(self, request):
        if len(self.listeners) >= 32:
            raise web.HTTPServiceUnavailable()
        waiter = asyncio.Event()
        self.listeners.add(waiter)
        self.demand.set()
        response = web.StreamResponse(
            headers={
                "Content-Type": "application/x-ndjson",
                "Cache-Control": "no-store",
            }
        )
        seen = {}
        try:
            await response.prepare(request)
            waiter.set()
            while not self.closing:
                with suppress(TimeoutError):
                    await asyncio.wait_for(waiter.wait(), 1)
                waiter.clear()
                event = {"schema": SCHEMA, "observed_at_ms": time.time_ns() // 1000000}
                for kind, pair in self.samples.items():
                    value = self.latest(kind)
                    if seen.get(kind) is not value:
                        event[kind] = value
                        seen[kind] = value
                async with asyncio.timeout(3):
                    await response.write(
                        json.dumps(
                            event, separators=(",", ":"), allow_nan=False
                        ).encode()
                        + b"\n"
                    )
        except (ConnectionError, TimeoutError):
            pass
        finally:
            self.listeners.discard(waiter)
            if not self.listeners:
                self.demand.clear()
        return response
