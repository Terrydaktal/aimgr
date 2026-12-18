"""Short-lived loopback frame leases. No paths, filenames or tokens in telemetry."""

import asyncio
import hashlib
import json
import secrets
import time

from aiohttp import web

MAX_PACKET = 16 * 1024**2 - 65536
MAX_FRAMES = 32


class FrameCache:
    def __init__(self, capacity=128 * 1024**2, ttl=300):
        self.capacity, self.ttl = capacity, ttl
        self.entries = {}
        self.decoded = {}
        self.decoder = asyncio.Lock()
        self.used = self.incoming = 0
        self.uploaded = self.hits = self.expired = 0

    def drop(self, token):
        entry = self.entries.pop(token, None)
        if entry:
            self.used -= len(entry[1])
            self.used -= len(self.decoded.pop(token, b""))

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

    async def handle(self, request, workers, action):
        self.expire()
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
                        if w["adapter"] == "python"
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

    async def pixels(self, token, body):
        """Reuse EXIF-corrected RGB only within a live lease. Old workers get encoded data."""
        if token not in self.entries:
            return body
        options = body[: body.index(b"\n")]
        packet = self.entries[token][1]
        async with self.decoder:
            if token in self.decoded:
                return options + b"\n" + self.decoded[token]
            if token not in self.entries:
                return body
            rgb = await asyncio.to_thread(rgb_packet, packet)
            if rgb and token in self.entries and self.used + len(rgb) <= self.capacity:
                self.decoded[token] = rgb
                self.used += len(rgb)
                return options + b"\n" + rgb
            return body


def rgb_packet(packet):
    import io
    import struct
    from PIL import Image, ImageOps

    end = packet.index(b"\n")
    header, raw = packet[:end], memoryview(packet)[end + 1 :]
    parts = []
    start = used = 0
    for length in json.loads(header):
        part = raw[start : start + length]
        start += length
        try:
            with Image.open(io.BytesIO(part), formats=["PNG", "JPEG", "WEBP"]) as image:
                if image.width * image.height > 16000000:
                    return None
                if used + image.width * image.height * 3 + 12 > MAX_PACKET:
                    return None
                image = ImageOps.exif_transpose(image).convert("RGB")
                part = b"RGB1" + struct.pack(">II", *image.size) + image.tobytes()
        except (OSError, ValueError, Image.DecompressionBombError):
            return None
        parts.append(part)
        used += len(part)
    result = json.dumps(list(map(len, parts))).encode() + b"\n" + b"".join(parts)
    return result if len(result) <= MAX_PACKET else None
