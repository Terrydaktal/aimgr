"""Exercise public routes against real sockets and isolated workers."""

import asyncio
import hashlib
import json
import struct

import gateway
import pytest
import registry
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from batching import Cohort, describe
from policy import Policy
from placement import Placement


@pytest.fixture
def mgr(monkeypatch):
    m = gateway.Manager(registry.generate())

    async def inspect(name):
        return {
            "state": "ready",
            "worker_state": "ready",
            "device": "cpu",
            "invocation": "fake",
        }

    async def unexpected(*args, **kwargs):
        raise AssertionError("Unexpected service access")

    monkeypatch.setattr(m, "inspect", inspect)
    monkeypatch.setattr(gateway, "execute", unexpected)
    return m


def test_routes(mgr):
    async def scenario():
        async with TestClient(TestServer(mgr.app())) as c:

            async def fetch(path, code=200, **kwargs):
                method = kwargs.pop("method", "GET")
                async with c.request(method, path, **kwargs) as r:
                    assert r.status == code, (r.status, await r.text())
                    return await r.json()

            v = "/v1/manager/"
            info = await fetch(v + "capabilities")
            spec = await fetch(info["openapi"])
            actual = {
                (verb.upper(), path)
                for path, ops in spec["paths"].items()
                for verb in ops
            }
            assert len(actual) == 60
            assert actual == {
                (method, p) for method, paths in info["routes"].items() for p in paths
            }
            model = await fetch(v + "models/minilm")
            assert model["id"] in (await fetch("/v1/text/capabilities"))["models"]
            assert (await fetch(v + "models"))["models"][model["id"]] == model
            assert (await fetch(v + "models/unknown", 404))["error"][
                "retryable"
            ] is False
            assert (await fetch(v + "scheduling/policy"))["classes"][0] == "interactive"
            base = v + "scheduling/reservations"
            for ttl in [True, 0, 31, "5"]:
                await fetch(
                    base, 400, method="POST", json={"worker": "minilm", "seconds": ttl}
                )
            token = (await fetch(base, method="POST", json={"worker": "minilm"}))[
                "token"
            ]
            assert mgr.scheduler.policy_queue.held("minilm")
            assert token not in str(await fetch(base))
            await fetch(base, 400, method="POST", json={"worker": "minilm"})
            await fetch(f"{base}/{token}/release", method="POST")
            assert not mgr.scheduler.policy_queue.held("minilm")
            await fetch("/v1/chat/cache/flush?model=qwen4", 409, method="POST")

            async def inventory(m, name):
                return dict(count=1, snapshots=[{"id": "opaque"}])

            mgr.events.inventory.get = inventory
            for suffix in ["statistics", "snapshots"]:
                data = await fetch("/v1/chat/cache/" + suffix + "?model=qwen4")
                assert ("snapshots" in data) == (suffix == "snapshots")
            async with c.get(v + "events") as r:
                assert json.loads(await r.content.readline())["event"] == "connected"
                mgr.events.publish("test")
                assert (
                    json.loads(await asyncio.wait_for(r.content.readline(), 1))["event"]
                    == "test"
                )

    asyncio.run(scenario())


def test_cancellation(mgr):
    async def scenario():
        async with (
            TestClient(TestServer(mgr.app())) as c,
            mgr.scheduler.lanes["minilm"],
        ):
            path = "/v1/text/embed"
            req = {"texts": ["must never appear in job records"]}
            v = "/v1/manager/"
            task = asyncio.create_task(
                c.post(path, json=req, headers={"X-Aimgr-Request-Id": "job42"})
            )
            try:
                async with asyncio.timeout(2):
                    while True:
                        queue = await (await c.get(v + "scheduling/queue")).json()
                        if queue["jobs"] and queue["jobs"][0]["position"]:
                            break
                        await asyncio.sleep(0.001)
                job = queue["jobs"][0]
                assert (
                    job["cancellable"]
                    and job["request_id"] == "job42"
                    and "never" not in str(queue)
                )
                endpoint = v + "jobs/" + str(job["id"])
                assert (await c.get(endpoint)).status == 200
                assert (await c.post(endpoint + "/cancel")).status == 200
                assert (await task).status == 409
                assert (await c.get(endpoint)).status == 404
                for val, status in [("1", 503), ("0", 400), ("nan", 400)]:
                    r = await c.post(
                        path, json=req, headers={"X-Aimgr-Deadline-Ms": val}
                    )
                    assert r.status == status
                    assert (await r.json())["error"]["retryable"] == (status == 503)
                assert not mgr.scheduler.buffered and not mgr.operations.jobs
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_coalesce(mgr):
    async def scenario():
        calls = []

        async def inference(request):
            payload = await request.json()
            calls.append(payload)
            return web.json_response(
                {
                    "embeddings": [[float(x)] for x in payload["texts"]],
                    "private": "hidden",
                }
            )

        app = web.Application()
        app.router.add_post("/{tail:.*}", inference)
        async with TestServer(app) as worker, TestClient(TestServer(mgr.app())) as c:
            mgr.workers["minilm"]["port"] = worker.port

            async def send(i):
                async with c.post(
                    "/v1/text/embed",
                    json={"texts": [str(i)]},
                    headers={"X-Aimgr-Profile": "bulk"},
                ) as r:
                    assert r.status == 200, await r.text()
                    assert (await r.json())["embeddings"] == [[float(i)]]

            async with mgr.scheduler.lanes["minilm"]:
                tasks = [asyncio.create_task(send(i)) for i in range(8)]
                async with asyncio.timeout(2):
                    while mgr.metrics["minilm"]["queued"] < 8:
                        await asyncio.sleep(0.001)
                await asyncio.sleep(0.01)
                overflow = await c.post("/v1/text/embed", json={"texts": ["other"]})
                assert overflow.status == 429 and overflow.headers["Retry-After"] == "1"
            await asyncio.gather(*tasks)
            assert (
                len(calls) < 8
                and not mgr.scheduler.buffered
                and not mgr.scheduler.batcher.groups
            )

    asyncio.run(scenario())


def test_batch_protocols():
    async def scenario():
        for mode in ["audio", "items", "texts"]:
            group = Cohort(mode, {"batch_size": 2} if mode == "audio" else {})
            futures = []
            for raw in [b"a", b"b"]:
                items = {
                    "items": [1],
                    "audio": [{"length": 1, "sha256": hashlib.sha256(raw).hexdigest()}],
                    "texts": [raw.decode()],
                }[mode]
                futures.append(group.add(items, raw, 1, 2, 1024, {}))
            path = {
                "items": "/v1/images/clip/embed/batch",
                "audio": "/v1/transcription/batch",
                "texts": "/v1/text/embed",
            }[mode]
            assert describe(path, group.payload())[0] == mode
            if mode == "audio":
                result = {
                    hashlib.sha256(raw).hexdigest(): raw.decode()
                    for raw in (b"a", b"b")
                }
                group.split({"results": result, "private": "secret"}, False)
                for future, letter in zip(futures, "ab", strict=True):
                    data = json.loads((await future).body)
                    assert (
                        list(data["results"].values()) == [letter]
                        and "private" not in data
                    )
            else:
                report = (
                    {
                        "items": [
                            dict(index=1, embedding=[2]),
                            dict(index=0, embedding=[1]),
                        ]
                    }
                    if mode == "items"
                    else {"embeddings": [[1], [2]]}
                )
                group.split(report, True)
                for index, future in enumerate(futures):
                    magic, meta, row = (await future).body.split(b"\n", 2)
                    assert magic == b"F32V1" and struct.unpack("<f", row) == (
                        index + 1,
                    )
                    if mode == "items":
                        assert json.loads(meta)["items"] == [{"index": 0}]
        with pytest.raises(ValueError):
            group.split({"embeddings": []}, False)

    asyncio.run(scenario())


def test_cost_and_age():
    p = Placement()
    for _ in range(3):
        p.observe("clip", "cpu", 1, 80, 100)
        p.observe("clip", "gpu", 1, 5, 1000)
    assert p.choose("clip", 1, False, False)
    assert not p.choose("clip", 64, False, False)
    assert p.safe_width(("clip", "a"), 16, True, 4) == 4
    assert p.safe_width(("clip", "b"), 16) == 16
    assert p.idle("clip", 2, 3) > 2
    policy = Policy()
    older = (0, 1, 3, "other", 100)
    newer = (1, 2, 0, "pi", 99)
    assert policy.rank(None, older, 2) > policy.rank(None, newer, 2)
    assert policy.rank(None, older, 3) < policy.rank(None, newer, 3)


def test_shared_status_probe(mgr):
    async def scenario():
        count = 0

        async def probe(name):
            nonlocal count
            count += 1
            await asyncio.sleep(0.01)
            return {"state": "ready"}

        await asyncio.gather(*(mgr.units.read("minilm", probe) for _ in range(12)))
        assert count == 1
        mgr.units.invalidate("minilm")
        await mgr.units.read("minilm", probe)
        assert count == 2

    asyncio.run(scenario())


def test_image_batch_keeps_lease_indices():
    async def scenario():
        group = Cohort("items", {})
        futures = []
        for body in [b'{"indices":[2,0]}\n[1,1,1]\nabc', b'{"indices":[1]}\n[1,1]\nde']:
            mode, meta, sizes, raw, limit, budget = describe(
                "/v1/images/face/detect/batch", body
            )
            assert mode == "items" and meta == {}
            futures.append(group.add(sizes, raw, len(body), limit, budget, {}))
        assert group.payload() == b"{}\n[1,1,1]\ncae"
        group.split(
            {"items": [dict(index=i, value=x) for i, x in enumerate("cae")]}, False
        )
        output = [json.loads((await f).body)["items"] for f in futures]
        assert output == [
            [dict(index=2, value="c"), dict(index=0, value="a")],
            [dict(index=1, value="e")],
        ]

    asyncio.run(scenario())


def test_client_documents(mgr):
    from api.export import export
    from api.compatibility import contracts

    for client in {"pi", "iris", "diarise", "tgbackman"}:
        paths = export(mgr.workers, client)["paths"]
        assert {
            (method.upper(), path) for path, ops in paths.items() for method in ops
        } == {(method, path) for name, method, path in contracts() if name == client}


def test_history_keeps_phases_separate(mgr, tmp_path):
    ops = mgr.operations
    ops.path = tmp_path / "test.sqlite"
    ops.record("clip", "iris", "success", 42, 11, 2, 120, 8)
    asyncio.run(ops.flush({}))
    stats = ops.summary(["clip"])["clip"]["iris"]
    for name, value in [
        ("queue", 11),
        ("load", 120),
        ("preparation", 8),
        ("inference", 42),
    ]:
        assert stats[name + "_ms"]["p50"] == value


def test_reservations_expire(monkeypatch):
    import policy
    from types import SimpleNamespace

    p = Policy()
    now = 100
    monkeypatch.setattr(policy, "time", SimpleNamespace(monotonic=lambda: now))
    p.reserve("whisper", 2)
    assert p.held("whisper")
    now += 3
    assert not p.held("whisper")
