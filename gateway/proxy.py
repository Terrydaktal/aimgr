"""Decode routing fields only. The original request is forwarded unchanged."""

import asyncio
import aiohttp
import msgspec
from api_routes import (
    AUDIO,
    CHAT,
    CHAT_HEALTH,
    CHAT_MODELS,
    LEGACY,
    NATIVE,
    WORKLOADS,
    canonical,
)


class Envelope(msgspec.Struct):
    model: object = None
    cache_salt: object = None
    coherence_request_nonce: object = None


decode = msgspec.json.Decoder(Envelope).decode


class Router:
    async def select(self, request, body):
        path = canonical(request.path)
        if path in AUDIO:
            return self.cfg["audio"]
        if path in WORKLOADS:
            return WORKLOADS[path]
        if path in LEGACY:
            return self.legacy
        model = request.query.get("model")
        if path in CHAT or path in NATIVE:
            try:
                payload = (
                    await asyncio.to_thread(decode, body)
                    if len(body) > 131072
                    else decode(body)
                )
            except (ValueError, RecursionError):
                return None
            if not isinstance(payload, Envelope):
                return None
            if path in CHAT:
                salt = payload.cache_salt
                if (
                    payload.coherence_request_nonce
                    or isinstance(salt, str)
                    and salt.startswith("qwen-chat-cache-v1:")
                ):
                    request["aimgr_app"] = "pi"
            model = payload.model
            if not model and path in NATIVE:
                return self.fleet
        if model is not None or path in CHAT:
            return self.models.get(model) if isinstance(model, str) else None
        if path in (CHAT_HEALTH, CHAT_MODELS):
            # Pi verifies exactly one advertised worker and its context window.
            try:
                async with asyncio.timeout(1):
                    async with self.http.get(
                        self.url(self.fleet) + "/health", allow_redirects=False
                    ) as resp:
                        if resp.status in (200, 503):
                            return self.fleet
            except (aiohttp.ClientError, TimeoutError):
                pass
            return self.legacy
        return self.fleet
