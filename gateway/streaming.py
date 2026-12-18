"""Bounded streaming proxy and content-free request counters."""

import time
import json
import asyncio
import aiohttp
from aiohttp import web
from api_routes import canonical, WORKLOADS, upstream as worker_path
from telemetry.operations import current_job
from telemetry.requests import finish
from maintenance import event

HOP = {
    "connection",
    "content-length",
    "transfer-encoding",
    "keep-alive",
    "proxy-authorization",
    "proxy-authenticate",
    "te",
    "trailer",
    "upgrade",
    "host",
    "expect",
    "cookie",
    "set-cookie",
    "x-aimgr-client",
    "x-frame-lease",
    "x-aimgr-profile",
    "x-aimgr-reservation",
    "x-aimgr-deadline-ms",
    "x-aimgr-request-id",
}


def headers(source):
    excluded = HOP | {
        v.strip().lower() for v in source.get("Connection", "").split(",")
    }
    return [(k, v) for k, v in source.items() if k.lower() not in excluded]


class Streaming:
    async def forward(self, request, name, body):
        from gateway_errors import error

        job = current_job.get() or {}
        job.update(phase="inference", ready=time.monotonic())
        writing = body is not None
        stats = self.metrics[name]
        if writing:
            stats["last_request"] = int(time.time())
            stats["requests"] += 1
            stats["active"] += 1
        response = None
        start = time.monotonic()
        code = 503
        first = None
        try:
            path = canonical(request.path)
            _, separator, query = request.raw_path.partition("?")
            url = self.url(name) + worker_path(path) + separator + query
            outgoing = headers(request.headers)
            group = job.get("cohort")
            if group:
                outgoing = [(k, v) for k, v in outgoing if k.lower() == "content-type"]
            if path in WORKLOADS and path.endswith("/batch"):
                outgoing = [
                    (k, v)
                    for k, v in outgoing
                    if k.lower() not in {"content-length", "content-type"}
                ]
                outgoing.append(("Content-Type", "application/octet-stream"))
            async with self.http.request(
                request.method,
                url,
                data=body,
                headers=outgoing,
                allow_redirects=False,
            ) as upstream:
                code = upstream.status
                if path in WORKLOADS and code == 200:
                    for k in (
                        "frames",
                        "inference_ms",
                        "oom_reductions",
                        "decode_ms",
                        "cache_hits",
                        "width",
                    ):
                        value = upstream.headers.get("X-Worker-" + k.replace("_", "-"))
                        if value is not None and value.isdigit() and len(value) < 12:
                            stats["last_" + k] = int(value)
                            if k in ("decode_ms", "inference_ms", "cache_hits"):
                                row = self.scheduler.usage.rows.get(
                                    (name, job.get("application", "other"))
                                )
                                if row is not None:
                                    metric = "worker_" + k
                                    row[metric] = row.get(metric, 0) + int(value)
                            if k == "frames":
                                job["frames"] = int(value)
                                stats["frames"] = stats.get("frames", 0) + int(value)
                if upstream.headers.get("X-Worker-Oom") == "1":
                    if key := job.get("shape"):
                        self.scheduler.placement.safe_width(
                            (name, key),
                            job.get("width", 4),
                            True,
                            stats.get("last_width"),
                        )
                    self.operations.record(name, job.get("application", "other"), "oom")
                    if upstream.status == 200:
                        self.operations.record(
                            name, job.get("application", "other"), "batch_retry"
                        )
                if upstream.status >= 400 and writing:
                    stats["errors"] += 1
                if group:
                    if code != 200:
                        group.fail(code if code >= 400 else 503)
                        return error(
                            "Combined inference failed", code if code >= 400 else 503
                        )
                    buf = bytearray()
                    async for chunk in upstream.content.iter_chunked(65536):
                        if len(buf) + len(chunk) > 32 * 2**20:
                            return error("Combined response too large", 502)
                        buf.extend(chunk)
                    first = time.monotonic()
                    stats["bytes"] += len(buf)
                    try:
                        report = await asyncio.to_thread(json.loads, buf)
                        response = group.split(
                            report,
                            request.headers.get("X-Aimgr-Vectors") == "f32-v1"
                            and name in ("clip", "minilm"),
                        )
                        if upstream.headers.get("X-Aimgr-Recycle") == "1":
                            response.headers["X-Aimgr-Recycle"] = "1"
                        return response
                    except (
                        TypeError,
                        KeyError,
                        IndexError,
                        ValueError,
                        RecursionError,
                        OverflowError,
                    ):
                        code = 502
                        return error("Invalid combined response", 502)
                response = web.StreamResponse(
                    status=upstream.status, headers=headers(upstream.headers)
                )
                await response.prepare(request)
                async for chunk in upstream.content.iter_any():
                    if first is None:
                        first = time.monotonic()
                    await response.write(chunk)
                    if writing:
                        stats["bytes"] += len(chunk)
                await response.write_eof()
                return response
        except (asyncio.CancelledError, ConnectionResetError):
            job["outcome"] = "cancelled"
            if writing:
                code = 499
                stats["cancelled"] += 1
            raise
        except (aiohttp.ClientError, TimeoutError) as exc:
            job["outcome"] = (
                "timeout" if isinstance(exc, TimeoutError) else "disconnected"
            )
            code = 503
            if writing:
                stats["errors"] += 1
            if response and response.prepared:
                # Never mark an interrupted SSE stream as a successful completion.
                if request.transport:
                    request.transport.close()
                return response
            return error(f"{name} worker unreachable. Check aimgr status {name}")
        finally:
            if writing:
                elapsed = finish(stats, start, first, code)
                event(
                    name,
                    "inference",
                    code=code,
                    elapsed_ms=elapsed,
                )
