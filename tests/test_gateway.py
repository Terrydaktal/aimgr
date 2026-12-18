"""Use fake engines and a real TCP disconnect. Never require the shared GPU."""

import asyncio
import json

import aiohttp
import gateway
from aiohttp import web
from aiohttp.test_utils import TestServer


async def exercise():
    pending = asyncio.Event()
    finished = asyncio.Event()

    async def chat(req):
        msg = await req.json()
        if msg.get("stream"):
            response = web.StreamResponse(
                headers={"Content-Type": "text/event-stream", "x-request-id": "abc"}
            )
            await response.prepare(req)
            try:
                await response.write(b"data: first\n\n")
                await pending.wait()
                await response.write(b"data: [DONE]\n\n")
            finally:
                finished.set()
            return response
        return web.json_response(
            {"model": msg["model"], "key": req.headers.get("X-Test")}, status=201
        )

    async def health(req):
        return web.json_response({"model": req.query.get("model")})

    updates = []

    async def schedule(req):
        assert req.query["model"] == "test"
        if req.method == "GET":
            return web.json_response({"request_ownership": True})
        update = await req.json()
        updates.append(update)
        return web.json_response({"applied": True, "priority": update["priority"]})

    backend = web.Application()
    backend.router.add_post("/v1/chat/completions", chat)
    backend.router.add_get("/health", health)
    backend.router.add_get("/v1/chat/scheduling", schedule)
    backend.router.add_post("/v1/chat/scheduling", schedule)
    async with TestServer(backend) as engine, aiohttp.ClientSession() as client:
        manager = gateway.Manager(
            {
                "gpu": {"share_with": "qwen4"},
                "legacy": "qwen38",
                "workers": {
                    "qwen4": {
                        "port": engine.port,
                        "adapter": "systemd-fleet",
                        "kind": "chat",
                        "device": "gpu",
                        "model": "test",
                    },
                    "qwen38": {
                        "port": 1,
                        "adapter": "radiance-legacy",
                        "kind": "chat",
                        "device": "gpu",
                        "model": "other",
                    },
                },
            }
        )
        async with TestServer(manager.app()) as server:
            url = server.make_url("/v1/chat/completions")
            async with client.get(server.make_url("/health?model=test")) as resp:
                assert (await resp.json())["model"] == "test"
            scheduling = server.make_url("/v1/chat/scheduling?model=test")
            async with client.get(scheduling) as resp:
                assert (await resp.json())["request_ownership"] is True
            lease = {
                "chat_id": "a" * 64,
                "client": "b" * 32,
                "answer": "c" * 32,
                "priority": 0,
            }
            for sequence, active in enumerate((True, True, False), 1):
                update = dict(lease, sequence=sequence, active=active)
                async with client.post(scheduling, json=update) as resp:
                    assert resp.status == 200
                    assert await resp.json() == {"applied": True, "priority": 0}
                assert updates.pop() == update
            unknown = scheduling.with_query(model="unknown")
            async with client.post(unknown, json=lease) as resp:
                assert resp.status == 400
            for path in ("/admin/fleet", "/v1/chat/admission", "/control"):
                async with client.post(server.make_url(path)) as resp:
                    assert resp.status == 404
            for body, status in (
                ({}, 400),
                ({"model": "unknown"}, 400),
                ({"model": "other"}, 503),
                ({"model": "test"}, 201),
            ):
                async with client.post(
                    url, json=body, headers={"X-Test": "ok"}
                ) as resp:
                    assert resp.status == status
                    if status == 201:
                        assert (await resp.json())["key"] == "ok"
            async with client.post(
                url, json={"model": "test"}, headers={"Origin": "https://example.org"}
            ) as resp:
                assert resp.status == 403
            async with client.post(url, json={"model": "test", "stream": True}) as resp:
                assert resp.headers["x-request-id"] == "abc"
                assert (
                    await asyncio.wait_for(resp.content.readline(), 1)
                    == b"data: first\n"
                )
                assert (await manager.manage({"action": "stop", "target": "qwen4"}))[
                    "code"
                ] == 75
                assert (await manager.manage({"action": "start", "target": "qwen38"}))[
                    "code"
                ] == 75
                await manager.manage({"action": "drain", "target": "qwen4"})
                async with client.post(url, json={"model": "test"}) as blocked:
                    assert blocked.status == 503
            await asyncio.wait_for(finished.wait(), 2)
            assert manager.metrics["qwen4"]["active"] == 0
            assert manager.metrics["qwen4"]["cancelled"] == 1
            await manager.manage({"action": "resume", "target": "qwen4"})
            pending.set()
            async with client.post(url, json={"model": "test", "stream": True}) as resp:
                assert await resp.read() == b"data: first\n\ndata: [DONE]\n\n"


def test_stream_and_disconnect():
    asyncio.run(asyncio.wait_for(exercise(), 10))


def test_pins_and_allowlist():
    import registry

    cfg = registry.generate()
    manager = gateway.Manager(cfg)
    assert len(manager.models) == 2
    assert len({w["port"] for w in cfg["workers"].values()}) == len(cfg["workers"])
    for request in (
        {"action": "handoff", "target": "qwen4", "contract": "old"},
        {"action": "current", "schema": "urn:aimgr:control:v2"},
        {"action": "start", "target": "unknown"},
        {"action": "guard", "target": "qwen4"},
    ):
        try:
            asyncio.run(manager.manage(request))
        except ValueError:
            continue
        raise AssertionError(json.dumps(request))


def test_exclusive_start_and_idle_only_attach(monkeypatch):
    import registry

    async def scenario():
        manager = gateway.Manager(registry.generate())
        entered = asyncio.Event()
        release = asyncio.Event()

        async def wait_control(req):
            entered.set()
            await release.wait()
            return {"code": 0}

        monkeypatch.setattr(gateway, "execute", wait_control)
        request = {"action": "start", "target": "qwen4", "if_free": True}
        task = asyncio.create_task(manager.manage(request))
        await entered.wait()
        assert not manager.blocked
        assert (await manager.manage({"action": "start", "target": "whisper"}))[
            "code"
        ] == 75
        release.set()
        await task
        assert not manager.transition
        await manager.manage({"action": "drain", "target": "qwen4"})
        await manager.manage(request)
        assert "qwen4" in manager.draining
        await manager.manage({"action": "resume", "target": "qwen4"})
        assert not manager.draining

    asyncio.run(asyncio.wait_for(scenario(), 3))


def test_pi_release_export_and_pin_refresh(tmp_path, monkeypatch):
    import hashlib
    import registry

    # A client release is independent of the particular installed systemd fleet.
    values = {"legacy_label": "test", "managed_services": [{"unit": "fixture"}], "model": "test"}
    monkeypatch.setattr(registry, "generate", lambda: {"contract": values})
    client = tmp_path / "integrations/pi/backend-lifecycle.json"
    client.parent.mkdir(parents=True)
    client.write_text("{}")
    launcher = tmp_path / "launchers/radiance/scripts/pi-radiance-launch-helper"
    launcher.parent.mkdir(parents=True)
    keys = json.loads((registry.ROOT / "configs/models.json").read_text())["pins"]
    launcher.write_text("".join(f"readonly {name}=old\n" for name in [*keys, "CLIENT_PINS_SHA256"]))
    registry.sync_client(client)
    manifest = launcher.parents[1] / "client/aimgr-v1.json"
    assert json.loads(manifest.read_bytes()) == {"schema": "urn:aimgr:release:v1", "qwen38": {"model": "test"}}
    expected = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert f"readonly CLIENT_PINS_SHA256={expected}" in launcher.read_text()
    assert "managed_services" in values
    stamp = manifest.stat().st_mtime_ns
    registry.sync_client(client)
    assert manifest.stat().st_mtime_ns == stamp
