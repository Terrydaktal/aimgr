"""Exercise residency and handover without loading models or contacting systemd."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import gateway
import handover
import parking
import registry
import residency
from telemetry.startup import parse, warm


def test_park_receipt_is_bound_to_invocation_and_audio(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    cfg = registry.generate()
    a = Mock(name="fleet")
    a.name = "qwen4"
    a.service.return_value = {"InvocationID": "a" * 32}
    a.identity.return_value = "container"
    a.fleet.return_value = dict(
        state="parked", in_flight=0, waiting=0, vram_bytes_per_card=0
    )
    monkeypatch.setattr(parking, "fleet", lambda cfg: a)
    monkeypatch.setattr(parking.chat, "gpu_is_free", lambda host: True)
    parking.receipt().write_text("b" * 32)
    assert "qwen4" in parking.peers(cfg, "whisper")
    parking.receipt().write_text("a" * 32)
    assert "qwen4" in parking.peers(cfg, "qwen38")
    a.fleet.return_value["waiting"] = 1
    assert "qwen4" in parking.peers(cfg, "whisper")
    a.fleet.return_value["waiting"] = 0
    assert "qwen4" not in parking.peers(cfg, "whisper")
    a.set_admission.assert_called_once_with("a" * 32, admit=False)


def test_failed_park_reopens_same_invocation(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    a = Mock()
    state = SimpleNamespace(
        service={"InvocationID": "a" * 32, "Restart": "no"}, identity="container"
    )
    a.observe.return_value = state
    a.fleet.return_value = {"state": "resident"}
    monkeypatch.setattr(parking, "action", Mock(side_effect=RuntimeError("park")))
    with pytest.raises(RuntimeError, match="park"):
        parking.suspend(a, state)
    a.set_admission.assert_called_with("a" * 32, admit=True)
    assert not parking.receipt().exists()


def test_start_phases_and_read_ahead(tmp_path, monkeypatch):
    import telemetry.startup as startup

    assert parse(
        [
            "unrelated",
            "2026-12-18T00:00:00Z Loading weights took 1.6 s",
            "2026-12-18T00:00:02Z Application startup complete",
        ]
    ) == {"weight_reads_ms": 1600, "api_ready_at_ms": 2000}
    path = tmp_path / "weight"
    path.write_bytes(b"z" * 8192)
    monkeypatch.setattr(startup, "available_mib", lambda: 12500)
    assert warm([path], asyncio.Event(), 1) == 8192
    monkeypatch.setattr(startup, "available_mib", lambda: 10000)
    assert warm([path], asyncio.Event(), 1) == 0


def test_driver_vram_can_veto_fleet_free_count(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    a = Mock()
    state = SimpleNamespace(
        service={"InvocationID": "a" * 32, "Restart": "no"}, identity="container"
    )
    a.observe.return_value = state
    monkeypatch.setattr(parking, "action", lambda adapter, op: "parked")
    monkeypatch.setattr(parking.chat, "gpu_is_free", lambda host: False)
    monkeypatch.setattr(
        parking, "time", SimpleNamespace(monotonic=Mock(side_effect=[10, 13]))
    )
    assert not parking.suspend(a, state)
    assert parking.receipt().read_text() == "a" * 32
    a.set_admission.assert_called_once_with("a" * 32, admit=False)


def test_restore_requires_same_parked_worker(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    a = Mock()
    a.name = "qwen4"
    token = "a" * 32
    a.service.return_value = {"InvocationID": token}
    a.fleet.return_value = {"state": "parked"}
    monkeypatch.setattr(parking, "fleet", lambda cfg: a)
    monkeypatch.setattr(parking.chat, "wait_for_gpu", lambda host: None)
    monkeypatch.setattr(parking, "action", lambda adapter, op: "resident")
    parking.receipt().write_text("b" * 32)
    assert parking.restore({}) is None
    a.set_admission.assert_not_called()
    parking.receipt().write_text(token)
    assert parking.restore({})["restored"]
    a.set_admission.assert_called_once_with(token, admit=True)
    assert not parking.receipt().exists()


def test_history_with_zero_cache_hits(tmp_path):
    from telemetry.operations import Operations

    op = Operations()
    op.path = tmp_path / "history.sqlite"
    counts = {
        "prefix_hit_rate_samples": 2,
        "prefix_hit_rate_sum": 0,
        "draft_accept_samples": 2,
        "draft_accept_sum": 0,
    }
    asyncio.run(op.flush({"engine": {"qwen4": counts}}))
    row = op.summary(["qwen4"])["qwen4"]["engine"]
    assert row["prefix_hit_rate"] == row["draft_accept"] == 0
    counts.update(prefix_hit_rate_samples=3, prefix_hit_rate_sum=1)
    asyncio.run(op.flush({"engine": {"qwen4": counts}}))
    assert op.summary(["qwen4"])["qwen4"]["engine"]["prefix_hit_rate"] == 0.33
