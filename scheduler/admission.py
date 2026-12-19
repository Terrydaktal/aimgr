"""Bound request memory, select a lane and hold GPU ownership through streaming."""

import asyncio
import json
import time
from contextlib import AsyncExitStack, asynccontextmanager
from api_routes import WORKLOADS, canonical
from policy import profile, seconds
from adaptive import shape, bucket
from telemetry.operations import current_job


class Deferred(Exception):
    def __init__(self, message, status=503):
        super().__init__(message)
        self.status = status


class Admission:
    @asynccontextmanager
    async def admit(self, name, request):
        m = self.manager
        stats = m.metrics[name]
        # One hour of mono 16 kHz FLAC can exceed 64 MiB. All reservations
        # still count towards the global background buffer budget.
        path = canonical(request.path)
        if m.workers[name]["adapter"] == "python":
            limit = 16 * 2**20
        elif path == "/v1/transcription/batch":
            limit = 48 * 2**20
        else:
            limit = 128 * 2**20 if path == "/v1/transcription/segments" else 64 * 2**20
        size = request.content_length
        if size is not None and size > limit:
            raise Deferred("Input too large", 413)
        reserve = size if size is not None else limit
        batch = path in WORKLOADS and path.endswith("/batch")
        kind = profile(request)
        bulk = kind in ("background", "maintenance")
        timeout = seconds(request, self.policy["queue_seconds"])
        reservation = request.headers.get("X-Aimgr-Reservation")
        deadline = time.monotonic() + timeout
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
        job = current_job.get() or {}
        start = time.monotonic()
        try:
            async with AsyncExitStack() as stack:
                try:
                    async with asyncio.timeout_at(deadline) as timer:
                        body = bytearray()
                        async for chunk in request.content.iter_chunked(65536):
                            if len(body) + len(chunk) > limit:
                                raise Deferred("Input too large", 413)
                            body.extend(chunk)
                        if not body:
                            raise Deferred("Empty input", 400)
                        if batch:
                            metadata = body
                            body = m.frames.resolve(body)
                            packet_token = json.loads(metadata)["lease"]
                        job["prepare"] = job.get("prepare", 0) + round(
                            (time.monotonic() - start) * 1000
                        )
                        joined = await self.batcher.join(
                            path, request, body, job, kind, self.lanes[name].locked()
                        )
                        if joined:
                            group, future = joined
                            if future is not None:
                                job["phase"] = "waiting for combined inference"
                                try:
                                    await group.sent.wait()
                                    if not timer.expired():
                                        timer.reschedule(None)
                                    response = await asyncio.shield(future)
                                finally:
                                    if not future.done():
                                        future.cancel()
                                yield response
                                return
                            stack.callback(group.fail)
                            job["cohort"] = group
                            body = (
                                await asyncio.to_thread(group.payload)
                                if group.length > 131072
                                else group.payload()
                            )
                            if len(body) > (16 * 2**20 if batch else limit):
                                raise Deferred("Combined input too large", 413)

                        def claim(lock):
                            return self.policy_queue.slot(
                                lock, kind, label, deadline, reservation, name, job
                            )

                        job.update(phase="waiting for worker", priority=kind)
                        await stack.enter_async_context(claim(self.lanes[name]))
                        stack.callback(self.waiting.pop, name, None)
                        items = 1
                        small = False
                        if name == "minilm":
                            # Small one-off lookups avoid loading a GPU encoder.
                            # Never evict an already warm worker to change placement.
                            self.prefer_cpu.discard(name)
                            if len(body) <= 2**21:
                                try:
                                    query = json.loads(body)
                                    if isinstance(query, dict) and isinstance(
                                        query.get("texts"), list
                                    ):
                                        items = max(1, len(query["texts"]))
                                    if (
                                        isinstance(query, dict)
                                        and query.get("precision", "fp32") == "fp32"
                                        and isinstance(query.get("texts"), list)
                                        and 1 <= len(query["texts"]) <= 4
                                    ):
                                        small = not bulk and len(body) <= 4096
                                except (ValueError, RecursionError):
                                    pass
                        if batch:
                            first = body.index(b"\n")
                            end = body.index(b"\n", first + 1)
                            opts = json.loads(body[:first])
                            items = (
                                len(opts["indices"])
                                if isinstance(opts.get("indices"), list)
                                else len(json.loads(body[first + 1 : end]))
                            )
                            job["shape"] = shape(opts)
                            width = opts.get("size", 4)
                            if type(width) == int and 1 <= width <= 32:
                                job["width"] = width
                                width = self.placement.safe_width(
                                    (name, job["shape"]), width
                                )
                                if width < opts.get("size", 4):
                                    opts["size"] = width
                                    body = (
                                        json.dumps(opts).encode()
                                        + b"\n"
                                        + body.partition(b"\n")[2]
                                    )
                            self.adaptive.profiles[name] = shape(opts)
                            self.persist_peaks()
                            stack.callback(self.adaptive.profiles.pop, name, None)
                        if name == "minilm":
                            self.adaptive.profiles[name] = (
                                f"text-{bucket(items, 1, 128)}"
                            )
                            stack.callback(self.adaptive.profiles.pop, name, None)
                        if path == "/v1/transcription/batch" and body.startswith(
                            b"ASR1\n"
                        ):
                            try:
                                head = body.index(b"\n", 5, 8200)
                                audio_meta = json.loads(body[5:head])
                                items = len(audio_meta["items"])
                                self.adaptive.profiles[name] = (
                                    f"audio-{bucket(audio_meta.get('batch_size'), 16, 16)}"
                                )
                                stack.callback(self.adaptive.profiles.pop, name, None)
                            except (
                                IndexError,
                                TypeError,
                                KeyError,
                                ValueError,
                                RecursionError,
                            ):
                                pass
                        job["items"] = items
                        if m.workers[name]["adapter"] == "python":
                            self.prefer_cpu.discard(name)
                            if self.placement.choose(name, items, small, bulk):
                                self.prefer_cpu.add(name)
                        while True:
                            job["phase"] = "checking worker"
                            job.pop("load_start", None)
                            device = await self.ready(name)
                            if "load_start" in job and name in self.leases:
                                job["load"] = job.get("load", 0) + round(
                                    1000 * (time.monotonic() - job["load_start"])
                                )
                            job["device"] = device
                            job["phase"] = "waiting for slot"
                            if device != "gpu":
                                break
                            revision = self.revisions[name]
                            self.waiting[name] = "Waiting for GPU slot"
                            async with AsyncExitStack() as slot:
                                # Shared transcription has its own serial worker lane.
                                # Independent image/text batches can overlap it once
                                # both services pass the host VRAM guards.
                                if m.workers[name].get("gpu_policy") != "shared":
                                    lane = (
                                        self.text_gpu
                                        if m.workers[name]["kind"] == "text"
                                        else self.gpu
                                    )
                                    await slot.enter_async_context(claim(lane))
                                while self.switch.busy() or self.switch.lock.locked():
                                    if (
                                        self.waiting.get(name)
                                        != "Waiting for chat to finish"
                                    ):
                                        self.yields[name] += 1
                                    self.waiting[name] = "Waiting for chat to finish"
                                    if name in m.draining:
                                        raise Deferred(f"{name} is draining")
                                    await self.policy_queue.wait(0.5)
                                margin = await self.dispatch_margin(name)
                                # A queued job may have yielded its worker for chat.
                                if (
                                    self.switch.busy()
                                    or self.switch.lock.locked()
                                    or revision != self.revisions[name]
                                    or name in m.transition
                                ):
                                    continue
                                # Reduce the inner batch only. No frame is dropped,
                                # and no audio packet or text is split across callers.
                                if (
                                    batch
                                    and margin is not None
                                    and margin < 1024
                                    and job.get("width")
                                ):
                                    width = min(
                                        opts.get("size", 4), 1 if margin < 512 else 2
                                    )
                                    opts["size"] = width
                                    body = (
                                        json.dumps(opts).encode()
                                        + b"\n"
                                        + body.partition(b"\n")[2]
                                    )
                                    job["width"] = width
                                    self.adaptive.profiles[name] = shape(opts)
                                self.switch.running_gpu[name] = True
                                stack.push_async_exit(slot.pop_all())
                                stack.callback(self.switch.running_gpu.pop, name)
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
                self.adaptive.recent[name].append(time.monotonic())
                if batch and not joined and name in self.adaptive.rgb:
                    before = time.monotonic()
                    body = await m.frames.pixels(packet_token, body)
                    job["prepare"] += round((time.monotonic() - before) * 1000)
                next_worker = None
                if bulk and batch:
                    predicted = self.placement.learn_next(label, name)
                    hint = opts.get("next_worker")
                    if (name, hint) in (
                        ("clip", "face"),
                        ("face", "paddle"),
                        ("face", "ocr"),
                        ("paddle", "ocr"),
                    ):
                        next_worker = hint
                    elif (
                        predicted in self.lanes
                        and m.workers[predicted]["adapter"] == "python"
                    ):
                        next_worker = predicted
                if next_worker:
                    task = asyncio.create_task(self.preload(next_worker))
                    self.tasks.add(task)
                    task.add_done_callback(self.tasks.discard)
                with self.usage.request(name, label, device):
                    before = time.monotonic()
                    if joined:
                        group.start()
                    yield body
                    if job.get("outcome") == "success" or job.get("served"):
                        self.residency.observe(name, device, items, bulk)
                        self.placement.observe(
                            name,
                            device,
                            items,
                            (time.monotonic() - before) * 1000,
                            job.get("load", 0),
                        )
        finally:
            if batch or name in ("minilm", "whisper"):
                self.persist_peaks()
            self.notify()
            self.buffered -= reserve
            if pending:
                stats["queued"] -= 1
                client["queued"] -= 1
            else:
                client["active"] -= 1
            self.last[name] = time.monotonic()
