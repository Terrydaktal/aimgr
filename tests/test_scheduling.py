"""Test both scheduling levels without model processes or GPU handovers."""

import asyncio

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from gateway import Manager


def test_scheduling_routes():
    asyncio.run(exercise())


async def exercise():
    received = []
    failure = None
    abi = "f" * 64

    async def legacy(req):
        assert not req.query
        msg = await req.json()
        received.append(msg)
        if failure:
            return web.json_response({"applied": False, "error": failure}, status=409)
        return web.json_response({"applied": True, "priority": msg["priority"]})

    backend = web.Application()
    backend.router.add_post("/qwen-radiance/priority", legacy)
    async with TestServer(backend) as engine, aiohttp.ClientSession() as http:
        manager = Manager({
            "gpu": {"share_with": "qwen4"},
            "scheduler": {"chat_idle_seconds": 30, "max_pending": 8, "internal": "hidden"},
            "legacy": "qwen38",
            "contract": {"data_abi": abi},
            "workers": {
                "qwen4": dict(port=1, adapter="systemd-fleet", kind="chat", device="gpu", model="native"),
                "qwen38": dict(port=engine.port, adapter="radiance-legacy", kind="chat", device="gpu", model="old+worker"),
            },
        })
        async with TestServer(manager.app()) as server:
            status = server.make_url("/v1/manager/scheduling")
            manager.scheduler.switch.parked = "qwen38"
            manager.scheduler.switch.pending = 1
            manager.metrics["qwen4"]["queued"] = 3
            async with http.get(status) as resp:
                assert resp.status == 200 and resp.headers["Cache-Control"] == "no-store"
                state = await resp.json()
                assert state["schema"] == "urn:aimgr:scheduling:v1"
                assert state["handover"]["return_worker"] == "qwen38"
                assert state["handover"]["waiting_chat"] == 1
                assert state["workers"]["qwen4"]["queued"] == 3
                assert state["policy"] == {"chat_idle_seconds": 30, "max_pending": 8}
                assert abi not in str(state)
            async with http.post(status, json={"action": "stop"}) as resp:
                assert resp.status in (404, 405)
            endpoint = server.make_url("/v1/chat/scheduling").with_query(model="old+worker")
            async with http.get(endpoint) as resp:
                assert await resp.json() == {
                    "schema": "urn:qwen-r9700:chat-scheduling:v1", "max_priority": 2,
                    "request_ownership": True, "tool_grace_seconds": 2,
                }
            assert received == []
            lease = dict(chat_id="a" * 64, answer="b" * 32, client="c" * 32, priority=2)
            for sequence, active in enumerate((True, True, False), 1):
                update = dict(lease, sequence=sequence, active=active)
                async with http.post(endpoint, json=update) as resp:
                    assert resp.status == 200
                    assert await resp.json() == {"applied": True, "priority": 2}
                assert received.pop() == dict(update, abi=abi)
            assert manager.metrics["qwen38"]["requests"] == 0
            assert manager.scheduler.switch.parked == "qwen38"
            for payload in (dict(update, abi="wrong"), {}, ["invalid"]):
                async with http.post(endpoint, json=payload) as resp:
                    assert resp.status == 400
            async with http.post(endpoint, data=b" " * 1025) as resp:
                assert resp.status == 413
            manager.draining.add("qwen38")
            async with http.post(endpoint, json=update) as resp:
                assert resp.status == 503
            manager.draining.clear()
            assert not received
            for failure, expected in (
                ("this chat has an active answer in another Pi window", 409),
                ("stale priority update", 400), ("expired answer lease", 400),
                ("Priority control requires the current Radiance connection", 503),
            ):
                async with http.post(endpoint, json=update) as resp:
                    assert resp.status == expected
            failure = None
            for alias in ("/v1/chat/priority", "/qwen-radiance/priority"):
                async with http.post(server.make_url(alias), json=dict(update, abi="old")) as resp:
                    assert resp.status == 200
                assert received.pop()["abi"] == "old"
