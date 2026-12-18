"""Lifecycle tests with simulated service identities and real HTTP clients."""

import asyncio

import aiohttp
import gateway
import pytest
import registry
from aiohttp import web
from aiohttp.test_utils import TestServer
from scheduler import Deferred


@pytest.fixture
def manager(monkeypatch):
    m = gateway.Manager(registry.generate())
    m.calls = []
    m.running = {}

    async def execute(req):
        n = req["target"]
        m.calls.append(req)
        if req["action"] == "start":
            new = n not in m.running
            m.running.setdefault(n, n + "-id")
            return {
                "code": 0,
                "report": {
                    "started": new,
                    "InvocationID": m.running[n],
                    "device": "gpu",
                },
            }
        if req["action"] == "stop":
            assert req.get("expected_invocation") == m.running[n]
            del m.running[n]
            return {"code": 0, "report": {"stopped": True}}
        raise AssertionError(req)

    async def inspect(n):
        return {
            "worker_state": "ready" if n in m.running else "offline",
            "invocation": m.running.get(n),
            "device": "gpu",
        }

    async def state(unit):
        return "inactive"

    monkeypatch.setattr(gateway, "execute", execute)
    monkeypatch.setattr(m, "inspect", inspect)
    monkeypatch.setattr(m, "unit_state", state)
    return m


def test_shared_vision_batch(manager):
    async def scenario():
        app = web.Application()

        async def echo(req):
            return web.Response(body=await req.read())

        path = "/v1/vision/clip/batch"
        app.router.add_post(path, echo)
        async with (
            TestServer(app) as worker,
            TestServer(manager.app()) as proxy,
            aiohttp.ClientSession() as client,
        ):
            manager.workers["clip"]["port"] = worker.port
            url = lambda suffix: proxy.make_url("/v1/vision/" + suffix)
            async with client.get(url("capabilities")) as r:
                assert (await r.json())["max_frames"] == 32 and not manager.calls
            packet = b"[2,3]\nabcde"
            async with client.post(url("frames"), data=b"[5]\nx") as r:
                assert r.status == 400 and not manager.frames.used
            async with client.post(url("frames"), data=packet) as r:
                lease = (await r.json())["lease"]
            for _ in range(2):
                async with client.post(url("clip/batch"), json={"lease": lease}) as r:
                    assert await r.read() == b"{}\n" + packet
            async with client.post(
                url("release"), headers={"X-Frame-Lease": lease}
            ) as r:
                assert r.status == 200 and not manager.frames.used
            async with client.post(url("clip/batch"), json={"lease": lease}) as r:
                assert r.status == 410 and not manager.scheduler.buffered

    asyncio.run(scenario())


def test_queue_and_cold_start(manager):
    async def scenario():
        m = manager
        started, done = asyncio.Event(), asyncio.Event()
        received = []

        async def handler(req):
            received.append(await req.read())
            started.set()
            await done.wait()
            return web.Response(body=received[-1])

        app = web.Application()
        path = "/v1/vision/clip"
        app.router.add_post(path, handler)
        async with (
            TestServer(app) as worker,
            TestServer(m.app()) as proxy,
            aiohttp.ClientSession() as client,
        ):
            m.workers["clip"]["port"] = worker.port
            url = proxy.make_url(path)

            async def send(data):
                async with client.post(url, data=data) as r:
                    return r.status, await r.read()

            assert (await send(b""))[0] == 400
            a = asyncio.create_task(send(b"a"))
            await started.wait()
            m.scheduler.policy["max_pending"] = 1
            b = asyncio.create_task(send(b"b"))
            while not m.metrics["clip"]["queued"]:
                await asyncio.sleep(0.005)
            assert (await send(b"c"))[0] == 429
            assert m.metrics["clip"]["active"] == 1
            assert (await m.manage({"action": "stop", "target": "clip"}))["code"] == 75
            assert received == [b"a"]
            done.set()
            assert await a == (200, b"a")
            assert await b == (200, b"b")
            assert len(m.calls) == 1
            assert not m.scheduler.buffered
            assert m.scheduler.leases["clip"]["id"] == "clip-id"
            m.scheduler.last["clip"] -= 121
            await m.scheduler.expire()
            assert not m.running and not m.scheduler.leases

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_pins_and_restart(manager, tmp_path):
    async def scenario():
        m = manager
        s = m.scheduler
        path = tmp_path / "leases.json"
        s.restore(path)
        await s.ready("face")
        await s.ready("ocr")
        await m.manage({"action": "start", "target": "ocr"})
        assert set(s.leases) == {"face"}
        s.leases.clear()
        s.restore(path)
        assert set(s.leases) == {"face"}
        m.running["face"] = "replacement"
        await s.release("face")
        assert not s.leases
        assert set(m.running) == {"face", "ocr"}
        await s.ready("clip")
        m.metrics["clip"]["active"] = 1
        await s.reclaim("qwen38")
        assert "clip" in m.running
        m.metrics["clip"]["active"] = 0
        await m.manage({"action": "start", "target": "qwen38"})
        assert "clip" not in m.running
        assert set(m.running) == {"face", "ocr", "qwen38"}

    asyncio.run(scenario())


class Incoming:
    @property
    def headers(self):
        return {"X-Aimgr-Client": "diarise"}

    path = "/transcribe_segments"
    content_length = 1

    @property
    def content(self):
        return self

    async def iter_chunked(self, size):
        yield b"a"


def test_priority_timeout_and_cancellation(manager):
    async def scenario():
        m = manager
        s = m.scheduler
        m.running["clip"] = "pinned"
        m.metrics["qwen4"]["active"] = 1

        async def use():
            async with s.admit("clip", Incoming()):
                return True

        first = asyncio.create_task(use())
        await asyncio.sleep(0.02)
        assert s.gpu.locked() and not first.done()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert not s.gpu.locked() and not s.buffered
        assert not m.metrics["clip"]["queued"]
        s.policy["queue_seconds"] = 0.02
        with pytest.raises(Deferred, match="timed out"):
            await use()
        assert m.metrics["clip"]["timeouts"] == 1
        m.metrics["qwen4"]["active"] = 0
        assert await use()
        assert not s.leases and not m.calls

    asyncio.run(scenario())


def test_whisper_waits_for_owner(manager, monkeypatch):
    async def scenario():
        async def owner(name):
            return "qwen4"

        monkeypatch.setattr(manager, "exclusive_owner", owner)
        s = manager.scheduler
        s.policy["queue_seconds"] = 0.03
        with pytest.raises(Deferred, match="qwen4"):
            async with s.admit("whisper", Incoming()):
                pytest.fail("Whisper admitted alongside Qwen")
        assert not manager.calls and not s.buffered
        assert not s.status("whisper")["reason"]
        assert s.status("whisper")["clients"]["diarise"] == {
            "active": 0,
            "queued": 0,
            "requests": 0,
        }

    asyncio.run(scenario())


def test_disconnect_during_start(manager, monkeypatch):
    async def scenario():
        m = manager
        entered, finish = asyncio.Event(), asyncio.Event()
        original = gateway.execute

        async def delayed(req):
            entered.set()
            await finish.wait()
            return await original(req)

        monkeypatch.setattr(gateway, "execute", delayed)

        async def request():
            async with m.scheduler.admit("ocr", Incoming()):
                pytest.fail("Disconnected input forwarded")

        job = asyncio.create_task(request())
        await entered.wait()
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
        assert not m.scheduler.buffered
        assert not m.metrics["ocr"]["queued"]
        finish.set()
        await asyncio.gather(*m.scheduler.tasks)
        assert m.scheduler.leases["ocr"]["id"] == "ocr-id"
        assert not m.transition
        await m.scheduler.release("ocr")
        assert not m.running

    asyncio.run(asyncio.wait_for(scenario(), 3))


def test_whisper_reclaims_idle_vision(manager, monkeypatch):
    async def scenario():
        m = manager
        await m.scheduler.ready("face")

        async def owner(name):
            return "face" if "face" in m.running else None

        monkeypatch.setattr(m, "exclusive_owner", owner)
        async with m.scheduler.admit("whisper", Incoming()):
            assert set(m.running) == {"whisper"}
            assert not m.scheduler.status("whisper")["reason"]
        m.scheduler.last["whisper"] -= 61
        await m.scheduler.expire()
        assert not m.running

    asyncio.run(asyncio.wait_for(scenario(), 4))


def test_whisper_discovery_admission_and_batch_recycle(manager):
    async def scenario():
        async def batch(request):
            assert "X-Aimgr-Client" not in request.headers
            assert await request.json() == {"fake": True}
            return web.json_response({"ok": True}, headers={"X-Aimgr-Recycle": "1"})

        app = web.Application()
        app.router.add_post("/transcribe_batch", batch)
        async with (
            TestServer(app) as worker,
            TestServer(manager.app()) as proxy,
            aiohttp.ClientSession() as client,
        ):
            manager.workers["whisper"]["port"] = worker.port
            async with client.get(
                proxy.make_url("/v1/transcription/capabilities")
            ) as r:
                caps = await r.json()
                assert caps["model"] == "large-v3" and caps["managed"]
                assert "/transcribe_batch" in caps["endpoints"]
                assert "loaded" not in caps
            assert not manager.calls
            url = proxy.make_url("/transcribe_batch")
            async with client.post(
                url, json={"fake": True}, headers={"X-Aimgr-Client": "tgbackman"}
            ) as r:
                assert await r.json() == {"ok": True}
            async with manager.scheduler.lanes["whisper"]:
                assert [c["action"] for c in manager.calls] == ["start", "stop"]
            manager.running["whisper"] = "manual"
            async with client.post(
                url,
                json={"fake": True},
                headers={"X-Aimgr-Client": "private-recording"},
            ) as r:
                assert r.status == 200
            async with manager.scheduler.lanes["whisper"]:
                assert manager.running["whisper"] == "manual"
                assert manager.metrics["whisper"]["requests"] == 2
                snapshot = await manager.telemetry.snapshot(["whisper"])
                clients = snapshot["workers"]["whisper"]["clients"]
                assert set(clients) == {"tgbackman", "other"}
                assert clients["tgbackman"] == {"active": 0, "queued": 0, "requests": 1}

    asyncio.run(scenario())


def test_disconnect_after_batch_keeps_lane_until_recycled(manager, monkeypatch):
    class Batch(Incoming):
        method = "POST"
        host = "127.0.0.1"
        raw_path = path = "/transcribe_batch"

    async def scenario():
        entered, finish = asyncio.Event(), asyncio.Event()
        original = manager.scheduler.release

        async def delayed(name, *, recycle):
            entered.set()
            await finish.wait()
            await original(name, recycle=recycle)

        async def forward(request, name, payload):
            return web.Response(headers={"X-Aimgr-Recycle": "1"})

        monkeypatch.setattr(manager.scheduler, "release", delayed)
        monkeypatch.setattr(manager, "forward", forward)
        first = asyncio.create_task(manager.proxy(Batch()))
        await entered.wait()
        first.cancel()  # The client closes its connection after receiving the body.
        await asyncio.sleep(0)
        try:
            assert manager.scheduler.lanes["whisper"].locked()
            second = asyncio.create_task(manager.proxy(Batch()))
            await asyncio.sleep(0)
            assert manager.metrics["whisper"]["queued"] == 1
        finally:
            finish.set()
        with pytest.raises(asyncio.CancelledError):
            await first
        await second
        assert [c["action"] for c in manager.calls] == [
            "start",
            "stop",
            "start",
            "stop",
        ]

    asyncio.run(asyncio.wait_for(scenario(), 3))


@pytest.mark.parametrize("chat", ["qwen4", "qwen38"])
def test_audio_yields_to_chat_and_resumes_next_window(
    manager, monkeypatch, chat, tmp_path
):
    async def scenario():
        m = manager
        s = m.scheduler
        s.restore(tmp_path / "leases.json")
        s.policy["chat_idle_seconds"] = 0
        m.running[chat] = chat + "-id"

        async def owner(target):
            return next((n for n in m.running if n != target), None)

        monkeypatch.setattr(m, "exclusive_owner", owner)
        order = []

        async def next_window():
            async with s.admit("whisper", Incoming()):
                assert set(m.running) == {"whisper"}
                order.append("next")

        async def answer():
            async with s.switch.interactive(chat):
                assert set(m.running) == {chat}
                order.append("chat")
                await asyncio.sleep(0.12)
                assert set(m.running) == {chat}

        async with s.admit("whisper", Incoming()):
            order.append("first")
            assert s.switch.parked == chat
            assert s.switch.path.read_text() == chat
            second = asyncio.create_task(next_window())
            foreground = asyncio.create_task(answer())
            await asyncio.sleep(0.05)
            assert order == ["first"] and set(m.running) == {"whisper"}
        await asyncio.gather(second, foreground)
        assert order == ["first", "chat", "next"]
        assert not s.buffered and not s.gpu.locked()
        s.last["whisper"] -= 61
        await s.expire()
        assert (
            set(m.running) == {chat}
            and not s.switch.parked
            and not s.switch.path.exists()
        )
        assert s.usage.report(["whisper"])["diarise"]["whisper"]["gpu_requests"] == 2

    asyncio.run(asyncio.wait_for(scenario(), 8))


def test_prompt_reclaims_before_preflight_and_ignores_manual_stop(manager, monkeypatch):
    async def scenario():
        m = manager
        s = m.scheduler

        async def owner(target):
            return next((n for n in m.running if n != target), None)

        monkeypatch.setattr(m, "exclusive_owner", owner)
        async with TestServer(m.app()) as proxy, aiohttp.ClientSession() as client:
            url = proxy.make_url("/v1/chat/resume")
            params = {"model": m.workers["qwen4"]["model"]}
            async with client.post(url, params=params) as response:
                assert response.status == 204
            assert not m.calls
            s.switch.remember("qwen4")
            m.running["whisper"] = "audio-id"
            s.changed(
                "whisper",
                {"started": True, "InvocationID": "audio-id", "device": "gpu"},
                True,
            )
            async with client.post(url, params={"model": "unknown"}) as response:
                assert response.status == 400
            assert not m.calls
            async with client.post(url, params=params) as response:
                assert response.status == 204
            assert set(m.running) == {"qwen4"}
            assert not s.switch.parked

    asyncio.run(asyncio.wait_for(scenario(), 4))


def test_chat_does_not_take_manually_started_audio(manager, monkeypatch):
    async def scenario():
        m = manager
        m.running["whisper"] = "manual"

        async def owner(name):
            return "whisper"

        monkeypatch.setattr(m, "exclusive_owner", owner)
        s = m.scheduler
        s.switch.remember("qwen4")
        s.policy["queue_seconds"] = 0.05
        with pytest.raises(TimeoutError):
            async with s.switch.interactive("qwen4"):
                pytest.fail("manual worker taken")
        assert not m.calls and not s.switch.pending and s.switch.parked == "qwen4"

    asyncio.run(scenario())


def test_declined_handoff_and_late_replacement(manager, monkeypatch):
    async def scenario():
        m = manager
        m.running["qwen4"] = "original"
        s = m.scheduler
        s.policy["chat_idle_seconds"] = 0

        async def refuse(req):
            assert req["expected_invocation"] == "original"
            m.running["qwen4"] = "replacement"
            return {"code": 75}

        monkeypatch.setattr(gateway, "execute", refuse)
        await s.switch.borrow("qwen4")
        assert not s.switch.parked and m.running == {"qwen4": "replacement"}

    asyncio.run(scenario())


def test_vision_queue_yields_across_pi_readiness_then_continues(manager):
    async def scenario():
        s = manager.scheduler
        manager.running["clip"] = "pinned"
        async with s.switch.interactive("qwen4", prepare=True):
            pass

        async def run():
            async with s.admit("clip", Incoming()) as body:
                return body

        task = asyncio.create_task(run())
        await asyncio.sleep(0.03)
        assert not task.done()
        async with s.switch.interactive("qwen4"):
            await asyncio.sleep(0.11)
            assert not task.done()
        assert await task == b"a"
        assert s.status("clip")["chat_yields"] == 1
        assert not s.switch.busy()
        assert not s.buffered

    asyncio.run(asyncio.wait_for(scenario(), 2))


def test_restore_intent_survives_manager_restart(manager, tmp_path):
    path = tmp_path / "leases.json"
    original = manager.scheduler
    original.restore(path)
    original.switch.remember("qwen4")
    original.observe(None, {"clip": 2400 * 2**20})
    next_manager = gateway.Manager(manager.cfg)
    next_manager.scheduler.restore(path)
    assert next_manager.scheduler.switch.parked == "qwen4"
    assert next_manager.scheduler.status("clip")["effective_budget_mib"] == 2700
    next_manager.scheduler.switch.remember(None)
    assert not original.switch.path.exists()


def test_unhealthy_worker_only_recycles_own_idle_invocation(manager,monkeypatch):
    async def scenario():
        s=manager.scheduler
        manager.running["clip"]="ours"
        s.changed("clip",{"started":True,"device":"gpu","InvocationID":"ours"},True)
        s.start_times["clip"]-=100
        async def inspect(name):
            return {"worker_state":"unreachable","invocation":manager.running[name]}
        monkeypatch.setattr(manager,"inspect",inspect)
        for _ in range(2):
            s.adaptive.probe_at.clear()
            await s.recover("clip")
        assert not manager.calls
        manager.running["clip"]="replacement"
        s.adaptive.probe_at.clear()
        await s.recover("clip")
        assert not manager.calls
        manager.running["clip"]="ours"
        for _ in range(3):
            s.adaptive.probe_at.clear()
            await s.recover("clip")
        assert manager.calls==[{"target":"clip","action":"stop","expected_invocation":"ours"}]
    asyncio.run(scenario())


def test_speculative_load_respects_foreground_and_manual_selection(manager):
    async def scenario():
        s=manager.scheduler
        manager.metrics["qwen4"]["active"]=1
        await s.preload("face")
        assert not manager.calls
        manager.metrics["qwen4"]["active"]=0
        manager.running["face"]="pinned"
        await s.preload("face")
        assert not manager.calls
        manager.running.clear()
        await s.preload("face")
        assert manager.calls[0]["if_free"] and manager.calls[0]["device"]=="gpu"
    asyncio.run(scenario())
