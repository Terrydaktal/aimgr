"""Lifecycle tests with simulated service identities and real HTTP clients."""

import asyncio
import json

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


@pytest.mark.parametrize(
    "prefix,upload",
    [
        ("/v1/images/", "upload"),
        ("/v1/frames/", "upload"),
        ("/v1/vision/", "frames"),
    ],
)
def test_shared_frame_batch(manager, prefix, upload):
    async def scenario():
        app = web.Application()

        async def echo(req):
            return web.Response(body=await req.read())

        app.router.add_post("/infer/batch", echo)
        async with (
            TestServer(app) as worker,
            TestServer(manager.app()) as proxy,
            aiohttp.ClientSession() as client,
        ):
            manager.workers["clip"]["port"] = worker.port
            url = lambda suffix: proxy.make_url(prefix + suffix)
            async with client.get(url("capabilities")) as r:
                assert (await r.json())["max_frames"] == 32 and not manager.calls
            packet = b"[2,3]\nabcde"
            async with client.post(url(upload), data=b"[5]\nx") as r:
                assert r.status == 400 and not manager.frames.used
            async with client.post(url(upload), data=packet) as r:
                lease = (await r.json())["lease"]
            # All three URL generations must share the same lease.
            for path in (
                "/v1/images/clip/embed/batch",
                "/v1/clip/embed/batch",
                "/v1/vision/clip/batch",
            ):
                async with client.post(
                    proxy.make_url(path), json={"lease": lease}
                ) as r:
                    assert await r.read() == b"{}\n" + packet
            async with client.post(
                url("release"), headers={"X-Frame-Lease": lease}
            ) as r:
                assert r.status == 200 and not manager.frames.used
            async with client.post(
                proxy.make_url("/v1/images/clip/embed/batch"), json={"lease": lease}
            ) as r:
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
        path = "/v1/images/clip/embed"
        app.router.add_post("/infer", handler)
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


def test_whisper_reclaims_idle_python_worker(manager, monkeypatch):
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


@pytest.mark.parametrize("batch_path", ["/transcribe_batch", "/v1/transcription/batch"])
def test_whisper_discovery_admission_and_batch_recycle(manager, batch_path):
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
                assert "/v1/transcription/batch" in caps["endpoints"]
                assert "loaded" not in caps
            assert not manager.calls
            url = proxy.make_url(batch_path)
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


def test_worker_queue_yields_across_pi_readiness_then_continues(manager):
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


def test_workload_routes_and_aliases(manager):
    from api_routes import ALIASES, WORKLOADS, routes

    pairs = set(routes(manager.workers))
    public = {(method, path) for method, path in pairs if path not in ALIASES}
    assert len(public) == 60
    assert ("GET", "/v1/manager/scheduling") in public
    assert ("POST", "/v1/manager/scheduling") not in pairs
    assert all(path.startswith("/v1/") and "vision" not in path for _, path in public)
    assert len(ALIASES) == 42
    assert len(pairs) == len(list(routes(manager.workers)))
    assert {path.split("/")[2] for _, path in public} == {
        "manager",
        "chat",
        "images",
        "text",
        "transcription",
    }
    renamed = {
        "/v1/health": "/v1/chat/health",
        "/v1/models": "/v1/chat/models",
        "/v1/completions": "/v1/chat/text-completions",
        "/v1/chat/completions/cache-preview": "/v1/chat/cache/preview",
        "/v1/chat/completions/prefetch-snapshot": "/v1/chat/cache/prefetch-snapshot",
        "/v1/chat/check-cache-reuse": "/v1/chat/cache/check-reuse",
        "/v1/chat/completions/warm-tool-grammar": "/v1/chat/warm-tool-grammar",
        "/v1/telemetry": "/v1/manager/telemetry",
        "/v1/telemetry/stream": "/v1/manager/telemetry/stream",
    }
    for op in ("capabilities", "upload", "release"):
        renamed["/v1/frames/" + op] = "/v1/images/" + op
    for op in ("clip/embed", "face/detect", "ocr/detect", "ocr/recognize"):
        for suffix in ("", "/batch"):
            renamed["/v1/" + op + suffix] = "/v1/images/" + op + suffix
    assert renamed.items() <= ALIASES.items()
    for alias, target in ALIASES.items():
        assert {m for m, p in pairs if p == alias} == {
            m for m, p in public if p == target
        }

    async def exercise():
        async def echo(req):
            return web.json_response(
                {
                    "method": req.method,
                    "path": req.path,
                    "query": list(req.query.items()),
                    "data": (await req.read()).decode(),
                }
            )

        app = web.Application()
        app.router.add_route("*", "/{rest:.*}", echo)
        async with (
            TestServer(app) as worker,
            TestServer(manager.app()) as proxy,
            aiohttp.ClientSession() as client,
        ):
            for spec in manager.workers.values():
                spec["port"] = worker.port
            async with client.get(proxy.make_url("/v1/images/capabilities")) as reply:
                assert set((await reply.json())["models"]) == set(WORKLOADS.values())
                assert not manager.calls
            async with client.post(
                proxy.make_url("/v1/images/upload"), data=b"[1]\nx"
            ) as reply:
                lease = (await reply.json())["lease"]
            for old, path in ALIASES.items():
                if path.startswith("/v1/manager/") or (
                    path.startswith("/v1/images/") and path not in WORKLOADS
                ):
                    continue
                method = "GET" if ("GET", path) in public else "POST"
                frame_batch = path in WORKLOADS and path.endswith("/batch")
                data = b"abc" if method == "POST" else None
                if path == "/v1/chat/text-completions" or old.startswith(
                    "/v1/chat/completions/"
                ):
                    data = json.dumps(
                        {"model": manager.workers[manager.fleet]["model"]}
                    ).encode()
                if frame_batch:
                    data = ('{"lease":"' + lease + '"}').encode()
                for url in (path, old):
                    query = "?embeddings=1&k=a%20b&k=c"
                    async with client.request(
                        method, proxy.make_url(url + query), data=data
                    ) as reply:
                        assert reply.status == 200, (url, await reply.text())
                        report = await reply.json()
                    expected = {
                        "/v1/health": "/health",
                        "/v1/chat/check-cache-reuse": "/qwen/check-cache-reuse",
                    }.get(old, old)
                    if path in WORKLOADS:
                        expected = "/infer/batch" if frame_batch else "/infer"
                        assert manager.metrics[WORKLOADS[path]]["requests"] > 0
                    assert report == {
                        "method": method,
                        "path": expected,
                        "query": [["embeddings", "1"], ["k", "a b"], ["k", "c"]],
                        "data": "{}\n[1]\nx" if frame_batch else (data or b"").decode(),
                    }
            async with client.post(
                proxy.make_url("/v1/images/release"), headers={"X-Frame-Lease": lease}
            ) as reply:
                assert reply.status == 200 and manager.frames.used == 0
            async with client.post(proxy.make_url("/v1/text/embed/batch")) as reply:
                assert reply.status == 404

    asyncio.run(asyncio.wait_for(exercise(), 12))


def test_unhealthy_worker_only_recycles_own_idle_invocation(manager, monkeypatch):
    async def scenario():
        s = manager.scheduler
        manager.running["clip"] = "ours"
        s.changed(
            "clip", {"started": True, "device": "gpu", "InvocationID": "ours"}, True
        )
        s.start_times["clip"] -= 100

        async def inspect(name):
            return {"worker_state": "unreachable", "invocation": manager.running[name]}

        monkeypatch.setattr(manager, "inspect", inspect)
        for _ in range(2):
            s.adaptive.probe_at.clear()
            await s.recover("clip")
        assert not manager.calls
        manager.running["clip"] = "replacement"
        s.adaptive.probe_at.clear()
        await s.recover("clip")
        assert not manager.calls
        manager.running["clip"] = "ours"
        for _ in range(3):
            s.adaptive.probe_at.clear()
            await s.recover("clip")
        assert manager.calls == [
            {"target": "clip", "action": "stop", "expected_invocation": "ours"}
        ]

    asyncio.run(scenario())


def test_speculative_load_respects_foreground_and_manual_selection(manager):
    async def scenario():
        s = manager.scheduler
        manager.metrics["qwen4"]["active"] = 1
        await s.preload("face")
        assert not manager.calls
        manager.metrics["qwen4"]["active"] = 0
        manager.running["face"] = "pinned"
        await s.preload("face")
        assert not manager.calls
        manager.running.clear()
        await s.preload("face")
        assert manager.calls[0]["if_free"] and manager.calls[0]["device"] == "gpu"

    asyncio.run(scenario())


@pytest.mark.parametrize("first,second", [("clip", "whisper"), ("whisper", "clip")])
def test_shared_gpu_jobs_overlap_and_chat_waits_for_both(manager, first, second):
    async def scenario():
        s = manager.scheduler
        answered = asyncio.Event()

        async def answer():
            async with s.switch.interactive("qwen4"):
                answered.set()

        async with s.admit(first, Incoming()):
            async with s.admit(second, Incoming()):
                assert set(s.switch.state()["background_workers"]) == {first, second}
                waiter = asyncio.create_task(answer())
                await asyncio.sleep(0.01)
                assert not answered.is_set()
            assert s.switch.state()["background_workers"] == [first]
            await asyncio.sleep(0.07)
            assert not answered.is_set()
        await waiter
        assert answered.is_set() and not s.switch.running_gpu

    asyncio.run(asyncio.wait_for(scenario(), 4))


def test_borrowed_gpu_allows_automatic_image_workers_and_restores_chat(manager):
    async def scenario():
        s = manager.scheduler
        s.switch.remember("qwen4")
        await s.ready("whisper")
        manual = await manager.manage({"target": "clip", "action": "start", "device": "gpu"})
        assert manual["code"] == 75 and "clip" not in manager.running
        async with s.admit("clip", Incoming()):
            assert manager.calls[-1].get("device") != "cpu"
            assert set(manager.running) == {"clip", "whisper"}
        async with s.switch.interactive("qwen4"):
            assert set(manager.running) == {"qwen4"}
            assert not s.switch.parked

    asyncio.run(asyncio.wait_for(scenario(), 4))


def test_text_images_and_audio_drain_on_cancellation(manager):
    async def scenario():
        s = manager.scheduler
        started = asyncio.Event()

        async def background():
            async with (
                s.admit("whisper", Incoming()),
                s.admit("clip", Incoming()),
                s.admit("minilm", Incoming()),
            ):
                assert set(s.switch.running_gpu) == {"clip", "whisper", "minilm"}
                assert s.status("minilm")["executing_gpu"]
                started.set()
                await asyncio.Future()

        task = asyncio.create_task(background())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        async with s.switch.interactive("qwen4"):
            assert not s.switch.running_gpu and not s.buffered
            assert not s.gpu.locked() and not s.text_gpu.locked()

    asyncio.run(asyncio.wait_for(scenario(), 4))


def test_warm_admission_denies_unsafe_growth_and_unknown_memory(manager, monkeypatch):
    import scheduler

    s = manager.scheduler
    manager.cfg["watch_systemd"] = True
    monkeypatch.setattr(
        scheduler,
        "current_residency",
        lambda cfg: {"whisper": 8 << 30, "clip": 1 << 30},
    )
    memory = {"free_mib": 6144, "headroom_mib": 3072}
    monkeypatch.setattr(scheduler, "gpu_stats", lambda cfg: memory)

    async def check():
        assert await s.dispatch_margin("clip") == 0
        memory["free_mib"] -= 1
        with pytest.raises(Deferred, match="headroom"):
            await s.dispatch_margin("clip")
        memory.clear()
        with pytest.raises(Deferred):
            await s.dispatch_margin("clip")

    asyncio.run(check())


def test_restore_plans_only_automatic_peers_and_retries_empty(manager, monkeypatch):
    s = manager.scheduler
    h = s.switch
    h.remember("qwen4")
    h.suspended = "owner"
    monkeypatch.setattr(s, "restore_capacity", lambda: 25600 + 2048)
    for n in ("whisper", "clip", "face"):
        s.leases[n] = {"device": "gpu", "id": n + "-id"}
    s.last["clip"] = 123
    assert h.compatible("qwen4") == {"clip": "clip-id"}
    assert h.compatible("qwen38") == {}
    h.retry_empty = True
    assert h.compatible("qwen4") == {}
    h.remember(None)
    assert h.compatible("qwen4") == {}


def test_pressure_caps_batches_without_losing_frames(manager, monkeypatch):
    from unittest.mock import AsyncMock

    s = manager.scheduler
    monkeypatch.setattr(s, "dispatch_margin", AsyncMock(return_value=400))

    async def scenario():
        app = web.Application()

        async def echo(req):
            return web.Response(body=await req.read())

        app.router.add_post("/infer/batch", echo)
        async with (
            TestServer(app) as worker,
            TestServer(manager.app()) as proxy,
            aiohttp.ClientSession() as client,
        ):
            manager.workers["clip"]["port"] = worker.port
            packet = b"[2,3]\nabcde"
            async with client.post(
                proxy.make_url("/v1/images/upload"), data=packet
            ) as r:
                lease = (await r.json())["lease"]
            async with client.post(
                proxy.make_url("/v1/images/clip/embed/batch"),
                json={"lease": lease, "size": 8},
            ) as r:
                header, raw = (await r.read()).split(b"\n", 1)
                assert json.loads(header)["size"] == 1 and raw == packet

    asyncio.run(scenario())


def test_rejected_peer_restore_retries_only_after_releasing_lease(manager, monkeypatch):
    async def scenario():
        s = manager.scheduler
        h = s.switch
        h.remember("qwen4")
        await s.ready("whisper")
        await s.ready("clip")
        h.suspended = "same-qwen4"
        monkeypatch.setattr(s, "restore_capacity", lambda: 30000)
        manage = manager.manage
        rejected = []

        async def reject(req, **kw):
            if "retain" in req:
                rejected.append(req["retain"])
                return {"code": 75}
            return await manage(req, **kw)

        monkeypatch.setattr(manager, "manage", reject)
        assert not await h.resume("qwen4")
        assert rejected == [{"clip": "clip-id"}] and h.parked == "qwen4"
        assert set(manager.running) == {"clip"}
        assert await h.resume("qwen4")
        assert set(manager.running) == {"qwen4"} and not h.parked

    asyncio.run(asyncio.wait_for(scenario(), 4))


def test_pressure_refusal_releases_all_queue_and_memory_claims(manager, monkeypatch):
    from unittest.mock import AsyncMock

    async def scenario():
        s = manager.scheduler
        monkeypatch.setattr(s, "dispatch_margin", AsyncMock(side_effect=Deferred("pressure")))
        with pytest.raises(Deferred, match="pressure"):
            async with s.admit("minilm", Incoming()):
                pytest.fail("Unsafe request reached inference")
        assert not s.text_gpu.locked() and not s.buffered and not s.switch.running_gpu
        assert not manager.metrics["minilm"]["queued"]
        assert not s.adaptive.profiles
        monkeypatch.setattr(s, "dispatch_margin", AsyncMock(return_value=3000))
        async with s.admit("minilm", Incoming()):
            assert s.status("minilm")["executing_gpu"]

    asyncio.run(asyncio.wait_for(scenario(), 4))
