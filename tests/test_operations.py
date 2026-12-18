"""Exercise the operational commands without contacting the live host."""

import asyncio
import io
import json
import time
from pathlib import Path

import pytest
from adaptive import Adaptive, shape
from frame_cache import FrameCache
from PIL import Image

import registry
from api.compatibility import contracts, verify
from deployment.rollback import Snapshot
from telemetry.operations import Operations
from telemetry.usage import Usage


def test_history_survives_restart_and_does_not_store_body(tmp_path):
    async def scenario():
        ops = Operations()
        ops.path = tmp_path / "stats.db"
        with ops.track("face", "secret client label") as j:
            assert ops.live(["face"])[0]["application"] == "other"
            j.update(outcome="success", ready=time.monotonic(), frames=2)
        assert not ops.live(["face"])
        for n in range(1, 101):
            ops.record("clip", "iris", "success", n, 2, 3, 100)
        ops.record("clip", "iris", "oom")
        report = {
            "iris": {
                "clip": {
                    "requests": 100,
                    "estimated_wh": 1.5,
                    "peak_worker_vram_bytes": 123,
                }
            }
        }
        await ops.flush(report)
        await ops.flush(report)
        new = Operations()
        new.path = ops.path
        await new.flush(
            {"iris": {"clip": {"requests": 2, "peak_worker_vram_bytes": 22}}}
        )
        row = new.summary(["clip"])["clip"]["iris"]
        assert row["requests"] == 102 and row["peak_worker_vram_bytes"] == 123
        assert row["outcomes"] == {"success": 100, "oom": 1}
        assert row["inference_ms"] == {"p50": 50, "p95": 95}
        assert row["queue_ms"]["p50"] == 2
        assert b"secret client label" not in new.path.read_bytes()

    asyncio.run(scenario())


def test_energy_no_stale_samples(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    usage = Usage()
    usage.sample({"socket_power_w": 180}, None)
    with usage.request("face", "iris", "gpu"):
        clock[0] += 2
    assert usage.report(["face"])["iris"]["face"]["estimated_wh"] == pytest.approx(0.1)


def test_admission_profiles_cooldown_and_recovery(monkeypatch):
    policy = Adaptive()
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    assert policy.idle("face", 120) == 120
    policy.recent["face"].append(100)
    assert policy.idle("face", 120) == 60
    for _ in range(3):
        policy.failed("face")
        policy.recent["face"].append(100)
    assert policy.cooling("face") and policy.idle("face", 120) == 240
    clock[0] += 301
    assert not policy.cooling("face")
    assert shape({"size": 3, "side": 1500, "precision": "fp16"}) == "4x2048-fp16"
    assert shape({"size": True, "side": -1, "precision": "secret"}) == "4x2048-fp32"


def test_exif_packet_lease_reuse():
    async def scenario():
        raw = io.BytesIO()
        im = Image.new("RGB", (12, 20))
        tag = im.getexif()
        tag[274] = 6
        im.save(raw, "JPEG", exif=tag)
        packet = json.dumps([len(raw.getvalue())]).encode() + b"\n" + raw.getvalue()
        cache = FrameCache()
        cache.used = len(packet)
        cache.entries["key"] = (time.monotonic() + 60, packet)
        body = cache.resolve(b'{"lease":"key"}')
        first = await cache.pixels("key", body)
        assert b"RGB1" + (20).to_bytes(4) + (12).to_bytes(4) in first
        accounted = cache.used
        assert await cache.pixels("key", body) == first and cache.used == accounted
        cache.drop("key")
        assert not cache.decoded and cache.used == 0

    asyncio.run(scenario())


def test_restore_files_and_links(tmp_path):
    values = tmp_path / "config", tmp_path / "current", tmp_path / "new"
    values[0].write_bytes(b"original")
    values[1].symlink_to("original")
    snapshot = Snapshot(values)
    values[1].unlink()
    for item in values:
        item.write_bytes(b"changed")
    snapshot.restore()
    assert values[0].read_bytes() == b"original"
    assert values[1].readlink() == Path("original")
    assert not values[2].exists()


def test_client_compatibility():
    workers = registry.generate()["workers"]
    verify(workers)
    assert {client for client, _, _ in contracts()} == {
        "iris",
        "pi",
        "tgbackman",
        "diarise",
    }
    del workers["paddle"]
    with pytest.raises(ValueError, match="iris"):
        verify(workers)


def test_installed_client_sources():
    home = Path.home()
    clients = {
        "iris": home / "Dev/iris/tools/media_indexer/coherence_client.py",
        "pi": home / "repos/pi-client/integrations/pi/qwen-radiance-priority.mjs",
        "diarise": home / "Dev/speech/diarise/server_client.py",
        "tgbackman": home / "Dev/tgbackman/src/tgbackman/voice_batch.py",
    }
    import re

    from api.routes import routes

    allowed = {p for _, p in routes(registry.generate()["workers"])}
    for path in clients.values():
        if path.exists():
            urls = set(re.findall(r"/v1/[a-z-]+(?:/[a-z-]+)+", path.read_text()))
            assert urls and not urls - allowed


def test_history_preserves_engine_rates(tmp_path):
    async def scenario():
        ops = Operations()
        ops.path = tmp_path / "history"
        account = Usage()
        for value in (100, 0, 300):
            account.rates("qwen4", {"decode_tps": value})
        await ops.flush(account.report(["qwen4"]))
        row = ops.summary(["qwen4"])["qwen4"]["engine"]
        assert row == {"decode_tps": 200, "decode_tps_samples": 2}

    asyncio.run(scenario())


def test_zero_draft_acceptance_counts_during_decode_only():
    account = Usage()
    account.rates("qwen4", {"decode_tps": 0, "draft_accept": 0.3})
    account.rates("qwen4", {"decode_tps": 100, "draft_accept": 0.0})
    account.rates("qwen4", {"decode_tps": 120, "draft_accept": 0.5})
    engine = account.report(["qwen4"])["engine"]["qwen4"]
    assert engine["draft_accept_samples"] == 2
    assert engine["draft_accept_sum"] == 0.5
