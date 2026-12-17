"""Short-lived loopback frame leases. No paths, filenames or tokens in telemetry."""

import asyncio
import hashlib
import json
import secrets
import time

from aiohttp import web

PREFIX = "/v1/vision/"
MAX_PACKET = 16 * 1024**2 - 65536
MAX_FRAMES = 32


class FrameCache:
    def __init__(self, capacity=128 * 1024**2, ttl=300):
        self.capacity, self.ttl = capacity, ttl
        self.entries = {}
        self.used = self.incoming = 0
        self.uploaded = self.hits = self.expired = 0

    def drop(self, token):
        entry = self.entries.pop(token, None)
        if entry:
            self.used -= len(entry[1])

    def expire(self):
        for token, (deadline, _) in list(self.entries.items()):
            if deadline <= time.monotonic():
                self.drop(token)
                self.expired += 1

    def stats(self):
        return {
            "bytes": self.used,
            "leases": len(self.entries),
            "uploaded_bytes": self.uploaded,
            "hits": self.hits,
            "expired": self.expired,
        }

    async def handle(self, request, workers):
        self.expire()
        action = request.path.removeprefix(PREFIX)
        if action == "capabilities":
            return web.json_response(
                {
                    "protocol": 1,
                    "max_frames": MAX_FRAMES,
                    "max_bytes": MAX_PACKET,
                    "ttl": self.ttl,
                    "models": {
                        n: w["model"]
                        for n, w in workers.items()
                        if w["kind"] == "vision"
                    },
                    "profiles": ["interactive", "bulk"],
                    "preprocessing": "siglip2-384-squash-v1",
                    "clip_auto": True,
                    "revision": "siglip2-buffalo-pp5-easyocr-en-minilm-v1",
                    "cache": self.stats(),
                },
                headers={"Cache-Control": "no-store"},
            )
        if action == "release":
            self.drop(request.headers.get("X-Frame-Lease"))
            return web.json_response({"ok": True})
        size = request.content_length
        if not size or size > MAX_PACKET:
            raise web.HTTPRequestEntityTooLarge(
                max_size=MAX_PACKET, actual_size=size or 0
            )
        if self.used + size > self.capacity or len(self.entries) + self.incoming >= 64:
            raise web.HTTPTooManyRequests(headers={"Retry-After": "1"})
        self.used += size
        self.incoming += 1
        try:
            async with asyncio.timeout(30):
                packet = await request.read()
            header, sep, data = packet.partition(b"\n")
            if not sep or len(header) > 1024:
                raise web.HTTPBadRequest()
            lengths = json.loads(header)
            if (
                not isinstance(lengths, list)
                or not 1 <= len(lengths) <= MAX_FRAMES
                or not all(type(n) is int and n > 0 for n in lengths)
                or sum(lengths) != len(data)
            ):
                raise web.HTTPBadRequest()
            digest = await asyncio.to_thread(lambda: hashlib.sha256(packet).hexdigest())
            token = secrets.token_urlsafe(24)
            self.entries[token] = (time.monotonic() + self.ttl, packet)
            self.uploaded += size
            return web.json_response({"lease": token, "sha256": digest})
        except BaseException as exc:
            self.used -= size
            if isinstance(exc, (ValueError, RecursionError)):
                raise web.HTTPBadRequest() from exc
            raise
        finally:
            self.incoming -= 1

    def resolve(self, body):
        self.expire()
        try:
            meta = json.loads(body)
            token = meta.pop("lease")
            if not isinstance(token, str):
                raise TypeError
            options = json.dumps(meta, allow_nan=False).encode()
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
            raise web.HTTPBadRequest() from exc
        if len(options) > 64000:
            raise web.HTTPBadRequest()
        if token not in self.entries:
            raise web.HTTPGone(text="Expired frame lease")
        packet = self.entries[token][1]
        self.entries[token] = (time.monotonic() + self.ttl, packet)
        self.hits += 1
        return options + b"\n" + packet
