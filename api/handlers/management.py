"""Public manager queries, scheduling controls and lifecycle events."""

import asyncio
import json
import time
from collections import deque
from aiohttp import web
from api_routes import MANAGEMENT, EXTRA_GET, EXTRA_POST
from contracts import capabilities, spec
from catalog import catalogue
from policy import CLASSES
from cache_api import Inventory


class Events:
    def __init__(self):
        self.items = deque(maxlen=256)
        self.generation = 0
        self.closed = False
        self.updated = asyncio.Event()
        self.inventory = Inventory()

    def publish(self, event, **fields):
        self.generation += 1
        self.items.append(
            dict(
                sequence=self.generation,
                time_ms=int(time.time() * 1000),
                event=event,
                **fields,
            )
        )
        self.updated.set()
        self.updated = asyncio.Event()

    async def shutdown(self, app):
        self.closed = True
        self.updated.set()

    async def stream(self, request):
        cursor = self.generation
        response = web.StreamResponse(
            headers={
                "Content-Type": "application/x-ndjson",
                "Cache-Control": "no-store",
            }
        )
        await response.prepare(request)

        async def emit(row):
            await asyncio.wait_for(response.write(json.dumps(row).encode() + b"\n"), 5)

        await emit(dict(event="connected", sequence=cursor))
        try:
            while not self.closed:
                ready = self.updated
                rows = [v for v in self.items if v["sequence"] > cursor]
                if rows:
                    if rows[0]["sequence"] != cursor + 1:
                        await emit(dict(event="resync"))
                    for row in rows:
                        await emit(row)
                        cursor = row["sequence"]
                    continue
                try:
                    await asyncio.wait_for(ready.wait(), 15)
                except TimeoutError:
                    await emit(dict(event="keepalive", sequence=cursor))
        except (ConnectionError, TimeoutError):
            pass
        return response


async def metadata(m, request, error):
    if not hasattr(request, "match_info"):
        return None
    path = request.match_info.route.resource.canonical
    if path not in EXTRA_GET and path not in EXTRA_POST:
        return None
    tail = path.removeprefix(MANAGEMENT)
    scheduler = m.scheduler
    policy = scheduler.policy_queue
    if request.method == "GET" and request.can_read_body:
        return error("Unexpected request body", 400)
    if path.startswith("/v1/chat/cache/"):
        if set(request.query) != {"model"} or len(request.query.getall("model")) != 1:
            return error("Select one chat model", 400)
    elif request.query:
        return error("Unexpected query parameters", 400)
    if request.method == "POST":
        if "Sec-Fetch-Site" in request.headers:
            return error("Browser control disabled", 403)
        if request.can_read_body and tail != "scheduling/reservations":
            return error("Unexpected request body", 400)

    def send(obj):
        return web.json_response(obj, headers={"Cache-Control": "no-store"})

    if tail == "capabilities":
        return send(capabilities(m.workers))
    if tail == "openapi.json":
        return send(spec(m.workers))
    if tail == "events":
        return await m.events.stream(request)
    if tail == "telemetry/history":
        result = await m.manage({"action": "history"})
        return send(result["report"])
    if tail == "scheduling/policy":
        return send(
            dict(
                **scheduler.policy,
                classes=CLASSES,
                aging_seconds=2,
                max_reservation_seconds=30,
                decisions=scheduler.placement.decisions,
                combined_requests=scheduler.batcher.combined,
                oom_reductions=dict(scheduler.placement.ooms),
                borrowing=scheduler.switch.costs(),
                residency=scheduler.residency.report(),
                startup=m.startup.last,
                read_ahead=m.startup.hints,
            )
        )
    if tail == "scheduling/reservations":
        if request.method == "GET":
            return send({"reservations": policy.reservations()})
        if (
            request.content_type != "application/json"
            or not 0 < (request.content_length or 0) <= 1024
        ):
            return error("Expected bounded JSON", 400)
        try:
            data = await request.json()
            if not isinstance(data, dict) or set(data) - {"worker", "seconds"}:
                raise ValueError
            name = data["worker"]
            if name not in m.workers:
                raise ValueError
            seconds = data.get("seconds", 10)
            token = policy.reserve(name, seconds)
        except (ValueError, TypeError, KeyError, RecursionError):
            return error("Invalid or conflicting reservation", 400)
        return send(dict(token=token, worker=name, seconds=seconds))
    if tail.endswith("/{token}/release"):
        token = request.match_info["token"]
        policy.reservations()
        if not policy.reserved.pop(token, None):
            return error("Unknown reservation", 404)
        policy.notify()
        return send({"released": True})
    if tail.startswith("jobs") or tail == "scheduling/queue":
        rows = m.operations.live(m.workers)
        if tail == "jobs":
            return send({"jobs": rows})
        if tail == "scheduling/queue":
            for j in rows:
                j["reason"] = j["reason"] or scheduler.waiting.get(j["worker"])
            return send(
                dict(
                    jobs=[j for j in rows if j["phase"] != "inference"],
                    **scheduler.snapshot(),
                )
            )
        key = request.match_info["job"]
        row = next((v for v in rows if str(v["id"]) == key), None)
        if not row:
            return error("Unknown job", 404)
        if request.method == "GET":
            return send(row)
        job = m.operations.jobs[row["id"]]
        if not job.get("task") or "ready" in job or job.get("committed"):
            return error("Only queued operations can be cancelled", 409)
        job["cancel_requested"] = True
        job["task"].cancel()
        return send({"cancel_requested": True})
    if tail.startswith("models") or path == "/v1/text/capabilities":
        models = catalogue(m.workers, m.identities, m.cfg.get("definitions"))
        if path == "/v1/text/capabilities":
            return send(
                dict(
                    models=[k for k, v in models.items() if v["kind"] == "text"],
                    max_items=128,
                    max_bytes=2**21,
                    formats=["json", "f32-v1"],
                )
            )
        if tail == "models":
            return send({"models": models})
        # A stable worker selector also handles Hub identifiers containing slashes.
        key = request.match_info["model"]
        if key in m.workers:
            key = m.workers[key]["model"]
        return send(models[key]) if key in models else error("Unknown model", 404)
    if path.startswith("/v1/chat/cache/"):
        target = request.query.get("model")
        name = m.models.get(target, target)
        if name not in (m.legacy, m.fleet):
            return error("Select one chat model", 400)
        if path.endswith("/flush"):
            if not m.adapters[name].flush:
                return error(
                    "Worker publishes its own checkpoints and has no flush operation",
                    409,
                )
            task = asyncio.create_task(m.manage({"action": "flush", "target": name}))
            m.jobs.add(task)
            task.add_done_callback(m._control_done)
            result = await asyncio.shield(task)
            m.events.inventory.expires.pop(name, None)
            if result["code"]:
                return error(
                    "Cache flush deferred or unavailable",
                    409 if result["code"] in (75, 76) else 503,
                )
            return send(result["report"])
        try:
            store = await m.events.inventory.get(m, name)
        except Exception:
            return error("Cache inventory unavailable")
        if path.endswith("/statistics"):
            store.pop("snapshots")
        return send(store)
    return error("Unknown endpoint", 404)
