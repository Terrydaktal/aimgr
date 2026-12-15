import asyncio
import json
import time
from types import SimpleNamespace

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer
import gateway
from telemetry.hub import Hub, SCHEMA
from telemetry.hardware import Sensors
from telemetry import cache


def test_stream_is_loopback_only_and_single_producer(monkeypatch):
    async def scenario():
        started = 0
        closed = asyncio.Event()

        async def observe(contract, send):
            nonlocal started
            started += 1
            send("cache", {"coverage": {"chats": [{"id": "private"}]}})
            try:
                await asyncio.Event().wait()
            finally:
                closed.set()

        monkeypatch.setattr(cache, "observe", observe)

        async def stats(req):
            return web.json_response(
                {
                    "decode_tps": 86.3,
                    "jobs": ["private"],
                    "kv_bytes_used": 20,
                    "requests": "private",
                }
            )

        backend = web.Application()
        backend.router.add_get("/stats", stats)
        async with TestServer(backend) as worker, aiohttp.ClientSession() as client:
            mgr = gateway.Manager(
                {
                    "gpu": {"share_with": "a"},
                    "legacy": "b",
                    "contract": {"cache_root": "test"},
                    "workers": {
                        n: dict(
                            port=worker.port,
                            adapter="systemd-fleet" if n == "a" else "radiance-legacy",
                            kind="chat",
                            device="gpu",
                            model=n,
                        )
                        for n in ("a", "b")
                    },
                }
            )
            async with TestServer(mgr.app()) as server:
                mgr.telemetry.publish("hardware", {"fan_percent": 33})
                url = server.make_url("/v1/telemetry/stream")
                async with client.get(
                    url, headers={"Origin": "http://example.org"}
                ) as resp:
                    assert resp.status == 403
                async with client.get(url) as a, client.get(url) as b:
                    for response in (a, b):
                        event = json.loads(
                            await asyncio.wait_for(response.content.readline(), 1)
                        )
                        assert (
                            event["schema"] == SCHEMA
                            and event["hardware"]["fan_percent"] == 33
                        )
                    assert started == 1
                    async with client.get(server.make_url("/v1/telemetry")) as response:
                        info = await response.json()
                        assert "private" not in json.dumps(info)
                        assert info["inference"] == {
                            "decode_tps": 86.3,
                            "kv_bytes_used": 20,
                        }
                        assert info["cache"] == {"tracked_chats": 1}
                        assert info["subscribers"] == 2
                    mgr.telemetry.publish("hardware", {"fan_percent": 42})
                    while True:
                        event = json.loads(
                            await asyncio.wait_for(a.content.readline(), 2)
                        )
                        if "hardware" in event:
                            assert event["hardware"]["fan_percent"] == 42
                            break
                await asyncio.wait_for(closed.wait(), 4)

    asyncio.run(scenario())


def test_suspended_card_and_missing_sensors(tmp_path):
    reader = Sensors.__new__(Sensors)
    reader.device = reader.monitor = tmp_path
    reader.sampler = SimpleNamespace(
        hwmon={
            "edge_c": (tmp_path / "edge", 1000),
            "junction_c": (tmp_path / "hot", 1000),
        }
    )
    (tmp_path / "power").mkdir()
    pm = tmp_path / "power/runtime_status"
    pm.write_text("suspended")
    assert reader.read(False) == (None, None)
    pm.write_text("active")
    for k, v in dict(
        edge=33000,
        hot=45000,
        pwm1=64,
        pwm1_max=255,
        mem_info_vram_used=400,
        mem_info_vram_total=200,
    ).items():
        (tmp_path / k).write_text(str(v))
    result, _ = reader.read(False)
    assert result["fan_percent"] == 25
    assert result["edge_millicelsius"] == 33000
    assert result["vram_used_bytes"] is None
    assert result["utilization_percent"] is None


def test_stale_readings_expire():
    hub = Hub(None)
    hub.samples["hardware"] = (time.monotonic() - 10, {"fan_percent": 50})
    assert hub.latest("hardware") is None


def test_disk_inventory_does_not_keep_an_offline_worker_live():
    disk = {"live": False, "observed_at_ms": 100_000, "chats": [{}]}
    assert not cache.has_live_status({"updated_at": 30}, disk, 100)
    assert not cache.has_live_status(None, disk, 100)
    assert not cache.has_live_status({"updated_at": float("nan")}, None, 100)
    assert cache.has_live_status({"updated_at": 99}, disk, 100)
    assert cache.has_live_status({"updated_at": 30}, {"live": True}, 100)
