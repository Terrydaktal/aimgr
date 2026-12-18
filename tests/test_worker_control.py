"""Exercise loopback worker operations without touching the real tunnel or GPU."""

import asyncio
import socket
from unittest.mock import AsyncMock

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer
import pytest

from cli import worker_http
import desktop
import gateway

BASE = "/v1/manager/workers"


def test_old_manager_uses_ssh(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    calls = []

    async def old_manager(request):
        calls.append((request.method, request.path))
        return web.json_response({"api": 1, "ok": True})

    async def exercise():
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", old_manager)
        async with TestServer(app) as server:
            monkeypatch.setattr(worker_http, "PORT", server.port)
            worker_http.master().parent.mkdir()
            with socket.socket(socket.AF_UNIX) as master:
                master.bind(str(worker_http.master()))
                master.listen(1)
                assert not await asyncio.to_thread(worker_http.available)
        assert calls == [("GET", "/v1/manager/health")]

    asyncio.run(exercise())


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
            monkeypatch.setattr(worker_http, "PORT", server.port)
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

            # Both local sockets belong to this test process, just as the real
            # OpenSSH master owns its control socket and forwarding listener.
            worker_http.master().parent.mkdir()
            with socket.socket(socket.AF_UNIX) as master:
                master.bind(str(worker_http.master()))
                master.listen(32)
                assert await asyncio.to_thread(worker_http.available)
                assert not worker_http.available("different-host")
                assert not worker_http.available(control_socket=tmp_path / "other")
                for op in ("drain", "resume", "start", "stop"):
                    assert await asyncio.to_thread(desktop.main, [op, "qwen4"]) == 0
                    assert ("qwen4" in manager.draining) == (op == "drain")
                assert [c.args[0]["action"] for c in execute.await_args_list] == ["load", "unload"]
                manager.metrics["qwen4"]["active"] = 1
                assert await asyncio.to_thread(desktop.main, ["unload", "qwen4"]) == 75
                manager.metrics["qwen4"]["active"] = 0
                assert execute.await_count == 2
                pins = dict(contract=gateway.digest(manager.cfg["contract"]),
                            profiles=gateway.digest(manager.cfg["profiles"]))
                for req in (dict(action="handoff", target="qwen4", start_service=True, if_free=True),
                            dict(action="unload", target="qwen4"), dict(action="current", target="current"),
                            *(dict(action="legacy", target="qwen38", operation=op)
                              for op in ("status", "start", "stop"))):
                    assert await asyncio.to_thread(worker_http.run, {**pins, **req}) == 0
                    received = execute.await_args.args[0]
                    assert req.items() <= received.items()
                assert execute.await_count == 8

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


def test_refuse_unverified_tunnel(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    worker_http.master().parent.mkdir()
    with socket.socket(socket.AF_UNIX) as master:
        master.bind(str(worker_http.master()))
        master.listen(1)
        monkeypatch.setattr(worker_http, "PORT", 0)
        with pytest.raises(ValueError, match="listener"):
            worker_http.verify_tunnel()
