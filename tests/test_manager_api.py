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
