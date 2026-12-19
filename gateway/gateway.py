"""Loopback inference gateway. Forwarding, scheduling and administration share lifecycle guards."""

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

import aiohttp
from management import Events, metadata
from unit_state import UnitState
from policy import profile, seconds
from proxy import Router
from streaming import Streaming, headers
from adapters import TYPES
from aiohttp import web
from control import control_path
from maintenance import event, open_log
from registry import CONFIG, digest
from scheduler import Deferred, Scheduler, gpu_stats
from telemetry.operations import Operations, current_job
from telemetry.startup import Startup
from telemetry.hub import Hub
from telemetry.requests import counters
from frame_cache import FrameCache
from api_routes import (
    AUDIO,
    AUDIO_CAPABILITIES,
    CHAT,
    FRAME_ACTIONS,
    LEGACY,
    NATIVE,
    RESUME,
    MANAGER_HEALTH,
    MANAGER_SCHEDULING,
    SCHEDULING,
    STREAM,
    TELEMETRY,
    WORKERS,
    WORKER_ACTIONS,
    WORKLOADS,
    canonical,
    routes,
)

HERE = Path(__file__).resolve().parent
ACTIONS = {
    "start",
    "stop",
    "load",
    "unload",
    "drain",
    "resume",
    "flush",
    "handoff",
    "legacy",
}
from gateway_errors import error


async def execute(req):
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        HERE / "lifecycle.py",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await process.communicate(json.dumps(req).encode())
    return {
        "code": process.returncode,
        "report": json.loads(out) if out else None,
        "error": err.decode(errors="replace")[:1024] if process.returncode else None,
    }


def worker_request(name, action, options):
    """Build a private control request. The caller cannot override the route."""
    if not isinstance(options, dict):
        raise ValueError("Expected an object")
    args = dict(options)
    mode = args.pop("mode", "worker")
    allowed = {"schema"}
    if mode == "worker":
        if action == "load":
            allowed.update(("device", "if_free"))
    elif mode == "pinned" and action in ("load", "unload"):
        if not {"contract", "profiles"} <= args.keys():
            raise ValueError("Missing release pins")
        allowed.update(("contract", "profiles"))
        if action == "load":
            action = "handoff"
            allowed.update(("if_free", "start_service"))
    elif mode == "legacy" and action in ("load", "unload"):
        allowed.add("contract")
    else:
        raise ValueError("Unsupported worker operation")
    if args.keys() - allowed:
        raise ValueError("Unexpected worker options")
    if mode == "legacy":
        args["operation"] = "start" if action == "load" else "stop"
        action = "legacy"
    return {"action": action, "target": name, **args}


class Manager(Router, Streaming):
    def __init__(self, config):
        self.cfg = config
        self.workers = config["workers"]
        self.adapters = {n: TYPES[w["adapter"]](n, w) for n, w in self.workers.items()}
        self.fleet = config["gpu"]["fleet"]
        self.legacy = config["legacy"]
        self.models = {
            w["model"]: n for n, w in self.workers.items() if w["kind"] == "chat"
        }
        self.metrics = {n: counters() for n in self.workers}
        self.telemetry = Hub(self)
        self.draining = set()
        self.transition = {}
        self.blocked = set()
        self.jobs = set()
        self.started = time.monotonic()
        self.events = Events()
        self.units = UnitState(self)
        self.chat_buffered = 0
        self.scheduler = Scheduler(self)
        self.frames = FrameCache()
        self.startup = Startup(self)
        self.identities = {}
        self.operations = Operations(
            config.get("retention", {}).get("history_days", 30)
        )

    def url(self, name):
        return f"http://127.0.0.1:{self.workers[name]['port']}"

    async def proxy(self, request):
        reserve = 0
        if request.method == "POST" and canonical(request.path) in (*CHAT, *NATIVE):
            reserve = (
                request.content_length
                if request.content_length is not None
                else 64 * 2**20
            )
            if reserve > 64 * 2**20:
                return error("Chat request too large", 413)
            if (
                self.chat_buffered + reserve
                > self.scheduler.policy.get("chat_buffer_mib", 256) * 2**20
            ):
                return error("Chat request buffer full", 429)
        self.chat_buffered += reserve
        try:
            return await self.route(request)
        except web.HTTPException as exc:
            if exc.status < 400:
                raise
            return error(exc.text or exc.reason, exc.status)
        finally:
            self.chat_buffered -= reserve

    async def route(self, request):
        if "Origin" in request.headers or not re.fullmatch(
            r"(?:localhost|127\.0\.0\.1)(?::[0-9]+)?", request.host
        ):
            return error("Loopback clients only", 403)
        if (
            request.headers.get("Content-Encoding", "identity") != "identity"
            or request.raw_path.split("?")[0] != request.path
        ):
            return error("Unsupported encoding", 400)
        path = canonical(request.path)
        extra = await metadata(self, request, error)
        if extra is not None:
            return extra
        if path.startswith(WORKERS + "/") or (
            path == WORKERS and "view" in request.query
        ):
            return await self.worker_control(request)
        if path in FRAME_ACTIONS:
            return await self.frames.handle(request, self.workers, FRAME_ACTIONS[path])
        if path == RESUME:
            name = self.models.get(request.query.get("model"))
            if not name or request.can_read_body:
                return error("Expected a configured model and no body", 400)
            # Pi verifies the API before the first completion. Wake only an
            # automatically displaced model, never a manually stopped worker.
            switch = self.scheduler.switch
            if name in self.draining:
                return error("Chat is draining")
            try:
                async with switch.interactive(name, prepare=True):
                    return web.Response(status=204)
            except TimeoutError:
                return error("Chat timed out waiting for a safe GPU handover")
        if path == AUDIO_CAPABILITIES:
            # Discovery must neither probe the default chat model nor claim the GPU.
            worker = self.workers.get(self.cfg.get("audio"))
            if not worker or worker["adapter"] != "whisper":
                return error("No Whisper worker configured", 404)
            return web.json_response(
                {
                    "ok": True,
                    "managed": True,
                    "audio_packet": "ASR1",
                    "backend": "faster-whisper",
                    "model": worker["model"],
                    "endpoints": sorted(AUDIO) + sorted(AUDIO.values()),
                },
                headers={"Cache-Control": "no-store"},
            )
        if path == MANAGER_HEALTH:
            # Liveness must work even if all workers are stopped or unresponsive.
            return web.json_response(
                {
                    "ok": True,
                    "api": 1,
                    "worker_control": True,
                    "build": HERE.name,
                    "unit_status": "dbus"
                    if self.units.bus and self.units.bus.connected
                    else "systemctl",
                    "uptime_seconds": int(time.monotonic() - self.started),
                },
                headers={"Cache-Control": "no-store"},
            )
        if path == MANAGER_SCHEDULING:
            return web.json_response(
                self.scheduler.snapshot(), headers={"Cache-Control": "no-store"}
            )
        if path == SCHEDULING:
            # Control updates must not queue behind the response they control
            # or count as inference and keep the GPU busy.
            if len(request.query.getall("model", [])) > 1:
                return error("Ambiguous scheduling model", 400)
            name = await self.select(request, None)
            if name not in self.workers:
                return error("Unknown scheduling model", 400)
            if request.method == "POST" and (
                name in self.draining or name in self.blocked
            ):
                return error(f"{name} is draining or changing state")
            return await self.chat_scheduling(request, name)
        if path == WORKERS:
            status = await self.telemetry.worker_status()
            # Expose only public model identifiers and the filtered status fields.
            # The legacy archive process can appear without a registry entry.
            rows = {
                name: {
                    "model": self.workers[name]["model"],
                    "kind": self.workers[name]["kind"],
                    "device": self.workers[name]["device"],
                    **row,
                }
                if name in self.workers
                else row
                for name, row in status.items()
            }
            return web.json_response(
                {"workers": rows}, headers={"Cache-Control": "no-store"}
            )
        if path == TELEMETRY:
            snapshot = await self.telemetry.snapshot(self.workers)
            snapshot["frame_cache"] = self.frames.stats()
            if request.query.get("detail") == "workers":
                snapshot["worker_status"] = await self.telemetry.worker_status()
            return web.json_response(
                snapshot,
                headers={"Cache-Control": "no-store"},
            )
        if path == STREAM:
            return await self.telemetry.stream(request)
        preparation = time.monotonic()
        background = path in AUDIO or path in WORKLOADS
        body = (
            await request.read()
            if request.method == "POST" and not background
            else None
        )
        name = await self.select(request, body)
        if name is None or name not in self.workers:
            return error("Unknown or missing model", 400)
        if path in CHAT or background:
            label = request.headers.get(
                "X-Aimgr-Client",
                request.get("aimgr_app", "other")
                if hasattr(request, "get")
                else "other",
            )
            with self.operations.track(name, label) as job:
                request_id = request.headers.get("X-Aimgr-Request-Id")
                if request_id is not None and not re.fullmatch(
                    r"[a-zA-Z0-9_.-]{1,64}", request_id
                ):
                    return error("Invalid request ID", 400)
                job.update(
                    start=preparation,
                    request_id=request_id,
                    task=asyncio.current_task(),
                    priority="interactive" if path in CHAT else profile(request),
                    prepare=round((time.monotonic() - preparation) * 1000),
                )
                self.events.publish("queued", worker=name, job=job["id"])
                try:
                    response = await self.dispatch(request, path, name, body)
                except asyncio.CancelledError:
                    if not job.get("cancel_requested"):
                        raise
                    job["outcome"] = "cancelled"
                    return error("Queued operation cancelled", 409)
                finally:
                    self.events.publish("finished", worker=name, job=job["id"])
                    self.scheduler.notify()
                job.setdefault(
                    "outcome",
                    "success" if response.status < 400 else f"http_{response.status}",
                )
                return response
        return await self.dispatch(request, path, name, body)

    async def worker_control(self, request):
        """Limit HTTP to the worker operations selected by the route."""
        name = request.match_info.get("worker")
        view = request.query.get("view")
        no_store = {"Cache-Control": "no-store"}
        if name is not None and name not in self.workers:
            return error("Unknown worker", 404)
        if request.method == "GET" and name and view is None:
            (info,) = await asyncio.gather(
                self.status_read(name), return_exceptions=True
            )
            worker = self.workers[name]
            return web.json_response(
                {
                    "name": name,
                    "model": worker["model"],
                    "kind": worker["kind"],
                    "device": worker["device"],
                    **self.telemetry.public_worker(info),
                },
                headers=no_store,
            )

        if "Sec-Fetch-Site" in request.headers:
            return error("Browser management requests are disabled", 403)
        try:
            if request.method == "GET":
                if request.can_read_body:
                    raise ValueError("Unexpected GET body")
                if name is None and view == "current":
                    req = {"action": "current", "target": "current"}
                elif name and view == "control":
                    req = {"action": "status", "target": name}
                elif name == self.legacy and view == "legacy":
                    req = {
                        "action": "legacy",
                        "target": name,
                        "operation": "status",
                        "contract": request.query.get("contract"),
                    }
                else:
                    raise ValueError("Unknown worker view")
            else:
                if request.query:
                    raise ValueError("Worker changes do not accept query parameters")
                action = WORKER_ACTIONS[request.match_info.route.resource.canonical]
                options = {}
                if request.can_read_body:
                    if request.content_type != "application/json":
                        return error("Expected application/json", 415)
                    raw = bytearray()
                    async for chunk in request.content.iter_chunked(4097):
                        raw.extend(chunk)
                        if len(raw) > 4096:
                            return error("Control request too large", 413)
                    options = json.loads(raw)
                req = worker_request(name, action, options)
            # A disconnected HTTP client must not cancel an admitted GPU switch.
            task = asyncio.create_task(self.manage(req))
            self.jobs.add(task)
            task.add_done_callback(self._control_done)
            result = await asyncio.shield(task)
        except (ValueError, RecursionError) as exc:
            return web.json_response(
                {"code": 2, "error": str(exc)[:256]}, status=400, headers=no_store
            )
        except (RuntimeError, OSError):
            return web.json_response(
                {"code": 2, "error": "Worker control unavailable"},
                status=503,
                headers=no_store,
            )
        status = {0: 200, 75: 409, 76: 409}.get(result["code"], 503)
        return web.json_response(result, status=status, headers=no_store)

    def _control_done(self, task):
        self.jobs.discard(task)
        if not task.cancelled():
            task.exception()

    async def chat_scheduling(self, request, name):
        """Bridge small answer lease messages without admitting a generation."""
        legacy = name == self.legacy
        no_store = {"Cache-Control": "no-store"}
        if legacy:
            abi = self.cfg.get("contract", {}).get("data_abi")
            if not isinstance(abi, str) or not re.fullmatch("[a-f0-9]{64}", abi):
                return error("Missing scheduling release identity")
            if request.method == "GET":
                # The pinned legacy worker has a write-only control endpoint.
                return web.json_response(
                    {
                        "schema": "urn:qwen-r9700:chat-scheduling:v1",
                        "max_priority": 2,
                        "request_ownership": True,
                        "tool_grace_seconds": 2,
                    },
                    headers=no_store,
                )

        payload = None
        if request.method == "POST":
            try:
                raw = bytearray()
                async for chunk in request.content.iter_chunked(1025):
                    raw.extend(chunk)
                    if len(raw) > 1024:
                        return error("Scheduling update too large", 413)
                payload = json.loads(raw)
            except (ValueError, RecursionError):
                return error("Invalid scheduling update", 400)
            if not isinstance(payload, dict) or set(payload) != {
                "chat_id",
                "client",
                "answer",
                "sequence",
                "priority",
                "active",
            }:
                return error("Invalid scheduling fields", 400)
            if legacy:
                payload["abi"] = abi

        route = LEGACY["/v1/chat/priority"] if legacy else SCHEDULING
        try:
            async with self.http.request(
                request.method,
                self.url(name) + route,
                params=None if legacy else request.query,
                json=payload,
                headers=headers(request.headers),
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=6),
            ) as reply:
                if reply.status not in (200, 400, 409, 503):
                    return error(
                        "Scheduling endpoint unavailable",
                        reply.status if 400 <= reply.status < 600 else 502,
                    )
                result = await reply.json(content_type=None)
                if not isinstance(result, dict):
                    raise ValueError("Invalid scheduling reply")
                if legacy and reply.status == 409:
                    # Native workers reserve 409 for competing answer owners.
                    message = result.get("error")
                    if message == "this chat has an active answer in another Pi window":
                        return error(message, 409)
                    if message in ("stale priority update", "expired answer lease"):
                        return error(message, 400)
                    return error("Worker rejected the scheduling lease")
                return web.json_response(result, status=reply.status, headers=no_store)
        except (aiohttp.ClientError, TimeoutError, ValueError, RecursionError):
            return error(f"{name} scheduling unavailable")

    async def dispatch(self, request, path, name, body):
        if path in CHAT:
            if name in self.draining:
                return error(f"{name} is draining")
            try:
                async with self.scheduler.switch.interactive(
                    name,
                    deadline=seconds(
                        request, self.scheduler.policy.get("queue_seconds", 120)
                    ),
                ):
                    if name in self.draining or name in self.blocked:
                        return error(f"{name} is draining or changing state")
                    label = request.get("aimgr_app", "other")
                    if request.headers.get("X-Aimgr-Client") == "pi":
                        label = "pi"
                    with self.scheduler.usage.request(name, label, "gpu"):
                        return await self.forward(request, name, body)
            except TimeoutError:
                return error("Chat timed out waiting for a safe GPU handover")
        if request.method == "POST" and (
            name in self.draining
            or (name in self.blocked and name not in self.scheduler.releasing)
        ):
            return error(f"{name} is draining or changing state")
        if name in self.scheduler.lanes:
            try:
                async with self.scheduler.admit(name, request) as payload:
                    if isinstance(payload, web.Response):
                        return payload
                    response = await self.forward(request, name, payload)
                    if response.status < 400:
                        current_job.get()["served"] = True
                    # Still holding this worker's lane. Only recycle our automatic
                    # lease, never a manually loaded or replacement invocation.
                    if (
                        path == "/v1/transcription/batch"
                        and response.headers.get("X-Aimgr-Recycle") == "1"
                    ):
                        await self.scheduler.background(
                            self.scheduler.release(name, recycle=True),
                            wait_on_cancel=True,
                        )
                    return response
            except Deferred as exc:
                if "timed out" in str(exc):
                    current_job.get()["outcome"] = "queue_timeout"
                event(name, "admission", code=exc.status)
                return error(str(exc), exc.status)
        return await self.forward(request, name, body)

    async def unit_info(self, name):
        return await self.units.info(name, self.systemctl_info)

    @staticmethod
    async def systemctl_info(name):
        proc = await asyncio.create_subprocess_exec(
            "systemctl",
            "--user",
            "show",
            "-p",
            "ActiveState,InvocationID,StatusText,ExecMainStartTimestampMonotonic,MainPID",
            name,
            stdout=asyncio.subprocess.PIPE,
        )
        out, _ = await proc.communicate()
        unit = out.decode().strip()
        if proc.returncode or not unit:
            raise ValueError
        return dict(line.split("=", 1) for line in unit.splitlines())

    async def unit_state(self, name):
        return (await self.unit_info(name))["ActiveState"]

    async def exclusive_owner(self, target, *, keep=()):
        # Check auxiliary GPU leases before disturbing a resident chat.
        # A pinned Python worker can prevent exclusive use even after Qwen stops.
        sharing = (
            target == self.cfg.get("audio")
            and self.workers[target].get("gpu_policy") == "shared"
        )
        # Before parking a resident chat the driver must still confirm an
        # empty device. Keep the old fencing for that transition.
        if sharing and not self.scheduler.switch.parked:
            for worker in self.workers.values():
                if worker["kind"] == "chat" and await self.unit_state(
                    worker["unit"]
                ) not in ("inactive", "failed"):
                    sharing = False
                    break
        for n, w in sorted(
            self.workers.items(), key=lambda item: item[1]["kind"] == "chat"
        ):
            if n == target:
                continue
            if (sharing or n in keep) and w.get("gpu_policy") == "opportunistic":
                continue
            unit = w.get("gpu_unit", w["unit"])
            if await self.unit_state(unit) not in ("inactive", "failed"):
                if (
                    target == self.cfg.get("audio")
                    and n == self.fleet
                    and self.scheduler.switch.parked == n
                    and (await self.inspect(n))["worker_state"] == "suspended"
                ):
                    continue
                return n
        return None

    async def status_read(self, name):
        return await self.units.read(name, self.inspect)

    async def inspect(self, name):
        worker = self.workers[name]
        if worker["adapter"] == "python" and self.identities:
            from inspect_host import identity
            from worker_layout import directories

            service, _ = directories(self.cfg["drive"], name)
            if (
                self.identities.get(name, {}).get("build")
                != (service / "current").resolve().name
            ):
                try:
                    self.identities[name] = await asyncio.to_thread(
                        identity, self.cfg, name
                    )
                except (OSError, ValueError, RuntimeError, KeyError, StopIteration):
                    self.identities.pop(name, None)
        result = {
            **worker,
            **self.identities.get(name, {}),
            "active": self.metrics[name]["active"],
        }
        try:
            async with asyncio.timeout(3):
                unit_info = await self.unit_info(worker["unit"])
                unit = unit_info["ActiveState"]
                if worker["adapter"] == "python":
                    accel_info = await self.unit_info(worker["gpu_unit"])
                    accel = accel_info["ActiveState"]
                    if accel not in ("inactive", "failed") or (
                        unit == "inactive" and accel == "failed"
                    ):
                        unit_info = accel_info
                        unit = accel
                        result["unit"] = worker["gpu_unit"]
                if worker["adapter"] == "python" and unit in ("active", "activating"):
                    result["device"] = (
                        "gpu" if result["unit"] == worker["gpu_unit"] else "cpu"
                    )
                result["invocation"] = unit_info.get("InvocationID")
                result["service"] = unit
                state = {
                    "inactive": "offline",
                    "failed": "failed",
                    "activating": "starting",
                    "deactivating": "unloading",
                }.get(unit)
                if state is None:
                    state = await self.adapters[name].probe(self, result, execute)
                    if result["active"]:
                        state = "generating"
        except (
            aiohttp.ClientError,
            OSError,
            TimeoutError,
            KeyError,
            TypeError,
            ValueError,
        ):
            state = "unreachable"
            if (
                name in self.scheduler.lanes
                and result.get("service") == "active"
                and time.monotonic() - self.scheduler.start_times.get(name, -1000) < 90
            ):
                state = "loading"
        if (
            state in ("loading", "starting", "warming")
            or self.transition.get(name) == "loading"
        ):
            detail = unit_info.get("StatusText") if result.get("service") else None
            result.setdefault(
                "stage", detail or "Starting service and waiting for readiness"
            )
            start = (
                int(unit_info.get("ExecMainStartTimestampMonotonic") or 0)
                if result.get("service")
                else 0
            )
            if start:
                result["stage_elapsed_seconds"] = round(
                    max(0, time.monotonic() - start / 1e6), 1
                )
        result["worker_state"] = state
        if name in self.draining:
            state = "draining"
        elif name in self.transition and state != "warming":
            state = self.transition[name]
        result.update(self.scheduler.status(name))
        if name in self.transition and self.transition[name] == "loading":
            result["reason"] = None
        result["capabilities"] = self.adapters[name].capabilities()
        result["state"] = state
        return result

    async def manage(self, req, *, automatic=False):
        if not isinstance(req, dict) or any(
            type(req[k]) is not bool for k in ("if_free", "start_service") if k in req
        ):
            raise ValueError("Invalid control request")
        # Existing unversioned clients use the original v1 dialect.
        if req.get("schema", "urn:aimgr:control:v1") != "urn:aimgr:control:v1":
            raise ValueError("Unsupported aimgr control schema")
        action, name = req["action"], req.get("target", "all")
        if "retain" in req and not automatic:
            raise ValueError("Only automatic handover can retain peers")
        if "suspend" in req and not automatic:
            raise ValueError("Only automatic handover can suspend a worker")
        if req.get("device") is not None and (
            req["device"] not in ("auto", "gpu", "cpu")
            or action not in ("start", "load")
            or self.workers.get(name, {}).get("adapter") != "python"
        ):
            raise ValueError(
                "--device requires a worker start or load and auto, gpu or cpu"
            )
        if action == "current":
            return await execute(req)
        if name != "all" and name not in self.workers:
            raise ValueError("Unknown worker")
        names = list(self.workers) if name == "all" else [name]
        if action in ("health", "status", "overview"):
            values = await asyncio.gather(*(self.inspect(n) for n in names))
            rows = dict(zip(names, values))
            if action == "overview":
                return {
                    "code": 0,
                    "report": {"workers": rows, "gpu": gpu_stats(self.cfg)},
                }
            return {"code": 0, "report": rows}
        if action == "jobs":
            return {"code": 0, "report": self.operations.live(names)}
        if action == "history":
            await self.operations.flush(self.scheduler.usage.report(self.workers))
            return {
                "code": 0,
                "report": await asyncio.to_thread(self.operations.summary, names),
            }
        if action == "telemetry":
            return {"code": 0, "report": await self.telemetry.snapshot(names)}
        if action == "usage":
            return {
                "code": 0,
                "report": {
                    "uptime_seconds": int(time.monotonic() - self.started),
                    "applications": self.scheduler.usage.report(names),
                    "handover": self.scheduler.switch.state(),
                },
            }
        if action == "metrics":
            return {
                "code": 0,
                "report": {
                    "gpu": gpu_stats(self.cfg),
                    "buffered_bytes": self.scheduler.buffered,
                    "handover": self.scheduler.switch.state(),
                    "usage": self.scheduler.usage.report(names),
                    "uptime_seconds": int(time.monotonic() - self.started),
                    "transition": dict(self.transition),
                    "frame_cache": self.frames.stats(),
                    "jobs": len(self.operations.jobs),
                    "draining": sorted(self.draining),
                    "workers": {n: self.metrics[n] for n in names},
                },
            }
        promotion = (
            automatic
            and action == "promote"
            and name in self.scheduler.lanes
            and self.workers[name]["adapter"] == "python"
        )
        if (action not in ACTIONS and not promotion) or name == "all":
            raise ValueError("Specify a worker and a supported action")
        if action == "flush" and not self.adapters[name].flush:
            raise ValueError("Standalone flush requires a running Qwen3.8 worker")
        if action in ("handoff", "legacy") or (
            action == "unload" and "contract" in req
        ):
            if name not in self.cfg["profiles"] or (
                action == "legacy" and name != self.legacy
            ):
                raise ValueError("Invalid Pi target")
            if req.get("contract") != digest(self.cfg["contract"]) or (
                action != "legacy"
                and req.get("profiles") != digest(self.cfg["profiles"])
            ):
                raise ValueError(
                    "Pi and manager release pins differ. Redeploy the manager first."
                )
            if action == "legacy" and req["operation"] == "status":
                return await execute(req)
        switch = self.scheduler.switch
        if (
            not automatic
            and switch.lock.locked()
            and self.workers[name]["kind"] in ("chat", "transcription")
        ):
            return {"code": 75, "error": "GPU handover in progress"}
        if action == "drain":
            self.draining.add(name)
            self.units.invalidate(name)
            self.events.publish("draining", worker=name)
            return {
                "code": 0,
                "report": {"draining": name, "active": self.metrics[name]["active"]},
            }
        if action == "resume":
            self.draining.discard(name)
            self.units.invalidate(name)
            self.events.publish("resumed", worker=name)
            return {"code": 0, "report": {"resumed": name}}
        op = req["operation"] if action == "legacy" else action
        starting = promotion or op in ("start", "load", "handoff")
        if (
            starting
            and not automatic
            and switch.parked
            and self.workers[name]["adapter"] == "python"
            and req.get("device") != "cpu"
        ):
            # A manually pinned GPU service cannot be reclaimed on Pi resume.
            if req.get("device") == "gpu":
                return {"code": 75, "error": "Chat restore pending"}
            req = dict(req, device="cpu")
        if not starting and not automatic and self.metrics[name]["queued"]:
            return {"code": 75, "error": "Requests queued. Drain the worker first."}
        affected = {name}
        if starting and self.workers[name]["device"] == "gpu":
            affected.update(k for k, w in self.workers.items() if w["device"] == "gpu")
        if (
            starting
            and not automatic
            and self.workers[name]["device"] == "gpu"
            and not (
                name == self.cfg.get("audio")
                and self.workers[name].get("gpu_policy") == "shared"
            )
            and not req.get("if_free")
            and not affected.intersection(self.transition)
            and not any(self.metrics[n]["active"] for n in affected)
        ):
            await self.scheduler.reclaim(name)
        if affected.intersection(self.transition) or any(
            self.metrics[n]["active"] for n in affected if n != name or not starting
        ):
            return {
                "code": 75,
                "report": {
                    "target": name,
                    "state": "busy",
                    "reason": "operation-in-progress",
                },
                "error": "GPU operation or request in progress",
            }
        # Reserve before the first await. An idle-only start cannot evict a peer.
        # Let the current model continue admitting requests during a read-only attach.
        self.transition.update({n: "draining" for n in affected})
        self.transition[name] = (
            "loading" if starting else "draining" if op == "flush" else "unloading"
        )
        self.events.publish("transition", worker=name, action=action)
        for n in affected:
            self.units.invalidate(n)
        if not starting:
            self.blocked.add(name)
        elif not req.get("if_free") and action != "legacy":
            self.blocked.update(affected - {name})
        try:
            if (
                not starting
                and self.workers[name]["kind"] == "transcription"
                and (await self.inspect(name))["worker_state"]
                in ("generating", "unreachable")
            ):
                raise ValueError("Whisper is busy or unreachable")
            began = time.time()
            if (
                starting
                and self.cfg.get("watch_systemd")
                and name == self.legacy
                and await self.unit_state(self.workers[name]["unit"])
                in ("inactive", "failed")
            ):
                self.startup.prefetch(name)
            start = time.monotonic()
            result = await execute(req)
            if starting and result["code"] == 0 and time.monotonic() - start > 1:
                self.startup.finished(name, began)
            if result["code"] == 75 and (result.get("report") or {}).get("reason"):
                self.scheduler.reason[name] = result["report"]["reason"]
            if (
                promotion
                and result["code"] == 0
                and result["report"]["device"] == "gpu"
            ):
                result = await self.check_promotion(name, result)
            if result["code"]:
                self.operations.record(name, "manager", action + "_failed")
            report = result.get("report")
            if result["code"] == 0:
                self.scheduler.residency.record(
                    name,
                    op,
                    round((time.monotonic() - start) * 1000),
                    report if isinstance(report, dict) else {},
                )
            event(
                name,
                action,
                code=result["code"],
                elapsed_ms=round((time.monotonic() - start) * 1000),
                device=report.get("device") if isinstance(report, dict) else None,
                automatic=automatic,
            )
            if not result["code"] and (starting or op in ("stop", "unload")):
                self.scheduler.changed(name, result.get("report") or {}, automatic)
                if not automatic and self.workers[name]["kind"] == "chat":
                    if starting:
                        switch.last_chat = time.monotonic()
                    if switch.parked and (switch.parked == name or starting):
                        switch.remember(None)
            if not result["code"] and op in ("stop", "unload"):
                self.draining.discard(name)
            return result
        finally:
            self.blocked.difference_update(affected)
            for n in affected:
                self.transition.pop(n, None)
                self.units.invalidate(n)
            self.events.publish(
                "transition_end",
                worker=name,
                action=action,
                code=result.get("code") if "result" in locals() else 2,
            )

    async def check_promotion(self, name, result):
        """Keep admission closed until a new GPU worker is healthy or CPU is restored."""
        invocation = result["report"]["InvocationID"]
        self.scheduler.start_times[name] = time.monotonic()
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            info = await self.inspect(name)
            if info["worker_state"] in ("failed", "offline"):
                break
            if info.get("invocation") and info["invocation"] != invocation:
                return {"code": 75, "error": "Worker replaced during promotion"}
            if info["worker_state"] == "ready" and info["device"] == "gpu":
                return result
            await asyncio.sleep(0.3)
        else:
            stopped = await execute(
                {"action": "stop", "target": name, "expected_invocation": invocation}
            )
            if stopped["code"]:
                return stopped
        fallback = await execute({"action": "start", "target": name, "device": "cpu"})
        if not fallback["code"]:
            fallback["report"]["fallback_reason"] = "GPU health check failed"
        return fallback

    async def control(self, reader, writer):
        self.jobs.add(asyncio.current_task())
        try:
            try:
                req = json.loads(await asyncio.wait_for(reader.readline(), 5))
                result = await self.manage(req)
            except (KeyError, ValueError, TypeError, OSError, TimeoutError) as exc:
                result = {"code": 2, "error": str(exc)[:512]}
            writer.write(json.dumps(result).encode() + b"\n")
            await writer.drain()
        except ConnectionError:
            pass
        finally:
            writer.close()
            self.jobs.discard(asyncio.current_task())

    async def resources(self, app):
        stop = asyncio.Event()
        if self.cfg.get("watch_systemd"):
            await self.units.connect()
        reaper = asyncio.create_task(self.scheduler.reaper(stop))
        async with aiohttp.ClientSession(
            auto_decompress=False,
            trust_env=False,
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=3, sock_read=1800),
        ) as session:
            self.http = session
            try:
                yield
            finally:
                self.units.close()
                stop.set()
                await reaper
                await self.scheduler.residency.save(force=True)
                await self.operations.flush(self.scheduler.usage.report(self.workers))
                if self.scheduler.tasks:
                    await asyncio.gather(*self.scheduler.tasks, return_exceptions=True)

    def app(self):
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.cleanup_ctx.append(self.resources)
        app.cleanup_ctx.append(self.telemetry.lifecycle)
        app.on_shutdown.append(self.telemetry.shutdown)
        app.on_shutdown.append(self.events.shutdown)
        for method, path in routes(self.workers):
            app.router.add_route(method, path, self.proxy)
        return app

    async def socket(self, app):
        path = control_path()
        path.parent.mkdir(mode=0o700, exist_ok=True)
        async with await asyncio.start_unix_server(self.control, path=path, limit=4096):
            yield
        if self.jobs:
            await asyncio.gather(*list(self.jobs), return_exceptions=True)


if __name__ == "__main__":
    os.umask(0o077)
    manager = Manager(json.loads(CONFIG.read_text()))
    open_log(Path.home() / ".local/state/aimgr/logs", manager.cfg["retention"])
    from inspect_host import identity

    for name in manager.workers:
        try:
            manager.identities[name] = identity(manager.cfg, name)
        except (OSError, ValueError, RuntimeError, KeyError, StopIteration) as exc:
            print(f"Unable to identify {name}: {exc}", file=sys.stderr)
    manager.operations.path = Path.home() / ".local/state/aimgr/statistics.sqlite"
    manager.scheduler.residency.bind(
        manager.operations.path.with_name("residency.json")
    )
    manager.cfg["watch_systemd"] = True
    manager.scheduler.restore(control_path().parent.parent / "aimgr-leases.json")
    app = manager.app()
    app.cleanup_ctx.append(manager.socket)
    web.run_app(
        app, host="127.0.0.1", port=18000, access_log=None, handler_cancellation=True
    )
