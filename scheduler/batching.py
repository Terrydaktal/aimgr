"""Combine compatible queued inputs. Never forward another caller's headers or results."""

import asyncio
import hashlib
import json
import struct
from typing import NamedTuple
import time
from aiohttp import web
from gateway_errors import error


def encode(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False).encode()


class Frames(NamedTuple):
    indices: list
    chunks: list


def describe(path, body):
    if path == "/v1/text/embed":
        meta = json.loads(body)
        texts = meta.pop("texts")
        if not isinstance(texts, list) or not all(
            isinstance(x, str) and x.strip() and len(x) <= 262144 for x in texts
        ):
            return
        return "texts", meta, texts, b"", 128, 2 << 20
    if path == "/v1/transcription/batch" and body.startswith(b"ASR1\n"):
        end = body.index(b"\n", 5)
        head, raw = body[5:end], memoryview(body)[end + 1 :]
        meta = json.loads(head)
        items = meta.pop("items")
        n = meta["batch_size"]
        if type(n) != int or not 1 <= n <= 16 or not isinstance(items, list):
            return
        pos = 0
        for row in items:
            if set(row) != {"length", "sha256"} or type(row["length"]) is not int:
                return
            end = pos + row["length"]
            if (
                end <= pos
                or end > len(raw)
                or hashlib.sha256(memoryview(raw)[pos:end]).hexdigest() != row["sha256"]
            ):
                return
            pos = end
        if pos == len(raw):
            return "audio", meta, items, raw, n, 48 << 20
    if path.startswith("/v1/images/") and path.endswith("/batch"):
        first = body.index(b"\n")
        end = body.index(b"\n", first + 1)
        head, sizes, raw = (
            body[:first],
            body[first + 1 : end],
            memoryview(body)[end + 1 :],
        )
        opts = json.loads(head)
        if "regions" in opts:
            return
        sizes = json.loads(sizes)
        if not all(type(x) == int and x > 0 for x in sizes) or sum(sizes) != len(raw):
            return
        indices = opts.pop("indices", list(range(len(sizes))))
        if (
            not isinstance(indices, list)
            or not indices
            or len(indices) > 32
            or not all(type(i) is int and 0 <= i < len(sizes) for i in indices)
            or len(set(indices)) != len(indices)
        ):
            return
        offsets = [0]
        for size in sizes:
            offsets.append(offsets[-1] + size)
        chunks = [raw[offsets[i] : offsets[i + 1]] for i in indices]
        return (
            "items",
            opts,
            [sizes[i] for i in indices],
            Frames(indices, chunks),
            32,
            16 << 20,
        )


class Cohort:
    def __init__(self, mode, meta):
        self.mode = mode
        self.meta = meta
        self.parts = []
        self.count = 0
        self.length = 0
        self.keys = set()
        self.sent = asyncio.Event()

    def add(self, items, raw, size, max_count, limit, job):
        if self.count + len(items) > max_count or self.length + size > limit:
            return None
        if self.mode == "audio":
            keys = {r["sha256"] for r in items}
            if len(keys) != len(items) or self.keys & keys:
                return None
            self.keys.update(keys)
        future = asyncio.get_running_loop().create_future()
        self.parts.append((items, raw, job, future))
        self.count += len(items)
        self.length += size
        return future

    def payload(self):
        items = [item for part, _, _, _ in self.parts for item in part]
        if self.mode == "texts":
            return encode(dict(self.meta, texts=items))
        head = (
            b"ASR1\n" + encode(dict(self.meta, items=items))
            if self.mode == "audio"
            else encode(self.meta) + b"\n" + encode(items)
        )
        pieces = [head, b"\n"]
        for _, raw, _, _ in self.parts:
            if isinstance(raw, Frames):
                pieces.extend(raw.chunks)
            else:
                pieces.append(raw)
        return b"".join(pieces)

    def start(self):
        for items, _, job, _ in self.parts:
            job.update(
                committed=True,
                phase="inference",
                ready=time.monotonic(),
                items=len(items),
            )
        self.sent.set()

    def fail(self, status=503):
        self.sent.set()
        for *_, future in self.parts:
            if not future.done():
                future.set_result(error("Combined inference unavailable", status))

    def split(self, report, vectors):
        field = {"texts": "embeddings", "items": "items", "audio": "results"}[self.mode]
        rows = report[field]
        if (
            not isinstance(rows, dict if self.mode == "audio" else list)
            or len(rows) != self.count
        ):
            raise ValueError("Incomplete worker result")
        if self.mode == "items" and any(
            type(item["index"]) is not int for item in rows
        ):
            raise ValueError("Invalid frame index")
        if self.mode == "items" and sorted(item["index"] for item in rows) != list(
            range(self.count)
        ):
            raise ValueError
        if self.mode == "items":
            rows = sorted(rows, key=lambda v: v["index"])
        if self.mode == "audio" and set(rows) != self.keys:
            raise ValueError
        offset = 0
        answers = []
        for items, source, job, future in self.parts:
            # Copy only fields in the public per-request protocol.
            data = {
                k: report[k]
                for k in (
                    "model",
                    "device",
                    "precision",
                    "backend",
                    "compute_type",
                    "gpu_widths",
                    "queue_wait_s",
                    "effective_batch_size",
                    "ram_peak_bytes",
                    "ram_bytes",
                    "ram_growth_bytes",
                    "host_available_bytes",
                    "elapsed_s",
                    "inference_s",
                    "elapsed_ms",
                    "decode_ms",
                    "batch_cap",
                    "oom_reductions",
                )
                if k in report
            }
            if self.mode == "audio":
                data[field] = {r["sha256"]: rows[r["sha256"]] for r in items}
            else:
                part = rows[offset : offset + len(items)]
                if self.mode == "items":
                    indices = (
                        source.indices
                        if isinstance(source, Frames)
                        else range(len(items))
                    )
                    part = [
                        dict(item, index=i)
                        for i, item in zip(indices, part, strict=True)
                    ]
                    data["batch_widths"] = [
                        min(len(items), max(report.get("batch_widths") or [1]))
                    ]
                data[field] = part
            offset += len(items)
            if vectors:
                matrix = (
                    data.pop("embeddings")
                    if field == "embeddings"
                    else [
                        item.pop("embedding")
                        for item in data[field]
                        if "embedding" in item
                    ]
                )
                dim = len(matrix[0]) if matrix else 1024
                if any(len(row) != dim for row in matrix):
                    raise ValueError("Inconsistent dimensions")
                data["matrix"] = [len(matrix), dim]
                raw = b"".join(struct.pack(f"<{dim}f", *row) for row in matrix)
                response = web.Response(
                    body=b"F32V1\n" + encode(data) + b"\n" + raw,
                    content_type="application/octet-stream",
                )
            else:
                response = web.json_response(data)
            answers.append((future, response))
        for future, response in answers:
            if not future.done():
                future.set_result(response)
        return answers[0][1]


class Batcher:
    def __init__(self):
        self.groups = {}
        self.last = {}
        self.combined = 0

    async def join(self, path, request, body, job, kind, backlog):
        # Group only bounded bulk input with identical options. No replay of
        # partial results, no credentials, no private query parameters.
        if (
            kind not in ("background", "maintenance")
            or getattr(request, "query_string", "")
            or any(
                k in request.headers
                for k in ("Authorization", "Cookie", "X-Aimgr-Deadline-Ms")
            )
            or "X-Aimgr-Reservation" in request.headers
        ):
            return None
        if not (path == "/v1/text/embed" or path.endswith("/batch")):
            return None
        try:
            desc = (
                await asyncio.to_thread(describe, path, body)
                if len(body) > 131072
                else describe(path, body)
            )
            if not desc:
                return None
            mode, meta, items, raw, max_count, limit = desc
            if not items or len(items) >= max_count:
                return None
            key = (
                path,
                encode(meta),
                kind,
                request.headers.get("X-Aimgr-Vectors"),
                request.headers.get("Content-Type"),
            )
            group = self.groups.get(key)
            now = time.monotonic()
            recent = now - self.last.get(path, 0) < 0.05
            self.last[path] = now
            if group:
                future = group.add(items, raw, len(body), max_count, limit, job)
                if future:
                    return group, future
                return None
            group = self.groups[key] = Cohort(mode, meta)
            try:
                future = group.add(items, raw, len(body), max_count, limit, job)
                if not future:
                    return None
                await asyncio.sleep(0.002 if recent or backlog else 0)
                if len(group.parts) > 1:
                    # A sealed packet has one lifetime. Do not let a later
                    # cancellation of one member abort another client's work.
                    if any(
                        f.cancelled() or j.get("cancel_requested")
                        for _, _, j, f in group.parts
                    ):
                        group.fail()
                        return None
                    for _, _, j, _ in group.parts:
                        j["committed"] = True
                    self.combined += len(group.parts) - 1
                    return group, None
            except BaseException:
                group.fail()
                raise
            finally:
                del self.groups[key]
        except (
            AttributeError,
            IndexError,
            TypeError,
            ValueError,
            KeyError,
            RecursionError,
            OverflowError,
        ):
            return None
