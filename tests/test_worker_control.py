"""Exercise loopback worker operations without touching the real tunnel or GPU."""

import asyncio
from unittest.mock import AsyncMock

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer
import pytest

import gateway

BASE = "/v1/manager/workers"


def test_worker_api(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    manager = gateway.Manager({
        "gpu": {"share_with": "qwen4"}, "legacy": "qwen38",
        "contract": {"data_abi": "a" * 64},
        "profiles": {"qwen4": {}, "qwen38": {}},
        "workers": {
            "qwen4": dict(port=1, adapter="systemd-fleet", kind="chat", device="gpu", model="native"),
            "qwen38": dict(port=2, adapter="radiance-legacy", kind="chat", device="gpu", model="old"),
        },
    })
    execute = AsyncMock(return_value={"code": 0, "report": {"state": "ok"}})
    monkeypatch.setattr(gateway, "execute", execute)
    manager.inspect = AsyncMock(return_value={"state": "idle", "path": "private"})
    manager.scheduler.reclaim = AsyncMock()

    async def exercise():
        @web.middleware
        async def check_headers(request, handler):
            assert "Authorization" not in request.headers
            return await handler(request)

        app = manager.app()
        app.middlewares.append(check_headers)
        async with TestServer(app) as server, aiohttp.ClientSession() as http:
            url = str(server.make_url(BASE + "/qwen4"))
            async with http.get(url) as response:
                assert response.status == 200
                assert await response.json() == dict(name="qwen4", model="native", kind="chat",
                                                     device="gpu", state="idle")
                manager.inspect.assert_awaited_once_with("qwen4")
            async with http.get(str(server.make_url(BASE + "/unknown"))) as response:
                assert response.status == 404
            async with http.get(url + "?view=control") as response:
                assert response.status == 200
                assert (await response.json())["report"]["qwen4"]["path"] == "private"
            for headers in ({"Origin": "http://localhost"}, {"Sec-Fetch-Site": "same-origin"},
                            {"Host": "example.invalid"}):
                async with http.post(url + "/load", headers=headers) as response:
                    assert response.status == 403
            async with http.post(url + "/drain") as response:
                assert response.status == 200 and manager.draining == {"qwen4"}
            async with http.post(url + "/resume") as response:
                assert response.status == 200 and not manager.draining
            for options in ([], {"action": "stop"}, {"target": "qwen38"}, {"if_free": 1},
                            {"mode": "pinned"}, {"mode": "pinned", "profiles": "a", "contract": "bad"}):
                async with http.post(url + "/load", json=options) as response:
                    assert response.status == 400
            async with http.post(url + "/load", json={"pad": "a" * 4100}) as response:
                assert response.status == 413
            execute.assert_not_called()

    asyncio.run(exercise())


def test_disconnect_does_not_cancel_admitted_change():
    from types import SimpleNamespace

    async def scenario():
        started = asyncio.Event()
        done = asyncio.Event()

        async def change(req):
            assert req == {"action": "unload", "target": "qwen4"}
            started.set()
            await done.wait()
            return {"code": 0}

        class Match(dict):
            route = SimpleNamespace(resource=SimpleNamespace(canonical=BASE + "/{worker}/unload"))

        manager = SimpleNamespace(workers={"qwen4": {}}, jobs=set(), manage=change)
        manager._control_done = lambda task: gateway.Manager._control_done(manager, task)
        request = SimpleNamespace(match_info=Match(worker="qwen4"), query={}, method="POST",
                                  headers={}, can_read_body=False)
        caller = asyncio.create_task(gateway.Manager.worker_control(manager, request))
        await asyncio.wait_for(started.wait(), 1)
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        job, = manager.jobs
        done.set()
        assert await job == {"code": 0}
        assert not manager.jobs

    asyncio.run(scenario())
