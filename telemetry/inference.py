"""Model-level counts only. Never cache a chat transcript or a /sessions response."""

import asyncio
import json
import math
import time

import aiohttp

FIELDS = (
    "prefill_tps",
    "decode_tps",
    "in_flight",
    "waiting",
    "kv_tokens_cached",
    "kv_tokens_used",
    "kv_tokens_max",
    "kv_bytes_total",
    "kv_bytes_used",
    "prefix_hit_rate",
    "preemptions",
    "draft_accept",
)


class NativeStats:
    def __init__(self):
        self.lock = asyncio.Lock()
        self.next_read = 0
        self.latest = None

    async def read(self, http, url):
        async with self.lock:
            if time.monotonic() < self.next_read:
                return self.latest
            self.latest = None
            try:
                async with (
                    asyncio.timeout(0.75),
                    http.get(url + "/stats", allow_redirects=False) as reply,
                ):
                    if reply.status == 200:
                        raw = bytearray()
                        async for chunk in reply.content.iter_chunked(16384):
                            if len(raw) + len(chunk) > 2**20:
                                break
                            raw.extend(chunk)
                        else:
                            obj = json.loads(raw)
                            if isinstance(obj, dict):
                                self.latest = {
                                    key: obj[key]
                                    for key in FIELDS
                                    if type(obj.get(key)) in (float, int)
                                    and math.isfinite(obj[key])
                                }
            except (
                TimeoutError,
                aiohttp.ClientError,
                OSError,
                ValueError,
                OverflowError,
                RecursionError,
            ):
                pass
            self.next_read = time.monotonic() + 0.25
            return self.latest
