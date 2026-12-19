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


def test_persist_only_costs_for_matching_workers(tmp_path):
    def scheduler():
        return gateway.Manager(registry.generate()).scheduler

    a = scheduler()
    path = tmp_path / "residency.json"
    a.residency.bind(path)
    a.manager.startup.last["clip"] = {"api_ready_at_ms": 400}
    a.placement.observe("clip", "gpu", 10, 200, 300)
    a.residency.record("clip", "stop", 700, {})
    a.placement.caps["clip", "square"] = 4
    a.placement.learn_next("private-client", "clip")
    asyncio.run(a.residency.save(force=True))
    assert "private-client" not in path.read_text()
    b = scheduler()
    b.residency.bind(path)
    assert b.manager.startup.last["clip"]["api_ready_at_ms"] == 400
    assert list(b.placement.samples["clip", "gpu", "unit"]) == [20]
    assert list(b.residency.unload["clip"]) == [700]
    assert b.placement.caps["clip", "square"] == 4
    c = scheduler()
    c.manager.workers["clip"]["model"] = "replaced"
    c.residency.bind(path)
    assert not c.manager.startup.last
    assert not c.placement.samples["clip", "gpu", "unit"]
    assert ("clip", "square") not in c.placement.caps
    path.write_text("[]")
    scheduler().residency.bind(path)


def test_cpu_retention_and_promotion_signals(monkeypatch):
    s = gateway.Manager(registry.generate()).scheduler
    r = s.residency
    s.leases["clip"] = dict(id="a", device="cpu")
    monkeypatch.setattr(residency, "available_mib", lambda: 16000)
    assert r.retention("clip", 120) == 480
    monkeypatch.setattr(residency, "available_mib", lambda: 5000)
    assert r.retention("clip", 120) == 15
    r.observe("clip", "cpu", 1, False)
    assert not r.should_promote("clip")
    r.observe("clip", "cpu", 60, True)
    assert r.should_promote("clip")
    r.blocked["clip"] = "a"
    r.observe("clip", "cpu", 60, True)
    r.opportunities()
    assert not r.should_promote("clip")
    r.capacity(0)
    assert not r.should_promote("clip")
    r.capacity(32768)
    assert r.should_promote("clip")


def test_victims_must_repay_cost_and_be_idle():
    s = gateway.Manager(registry.generate()).scheduler
    r = s.residency
    s.leases["clip"] = dict(id="a", device="gpu")
    s.last["clip"] = time.monotonic() - 60
    s.usage.vram["clip"] = 6000 * residency.MIB
    r.capacity(s.manager.cfg["gpu"]["headroom_mib"])
    for _ in range(3):
        s.placement.observe("face", "cpu", 1, 100, 100)
        s.placement.observe("face", "gpu", 1, 10, 200)
        s.placement.observe("clip", "gpu", 1, 10, 2000)
    assert not r.victims("face", 1)
    assert r.victims("face", 128) == ["clip"]
    s.manager.metrics["clip"]["active"] = 1
    assert not r.victims("face", 128)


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


def test_automatic_suspend_pressure_and_restart(tmp_path, monkeypatch):
    async def scenario():
        m = gateway.Manager(registry.generate())
        m.cfg["watch_systemd"] = True
        h = m.scheduler.switch
        path = tmp_path / "leases.json"
        h.restore(path)
        token = "a" * 32
        row = dict(worker_state="ready", invocation=token)
        m.inspect = AsyncMock(return_value=row)
        m.manage = AsyncMock(return_value=dict(code=0, report=dict(suspended=True)))
        monkeypatch.setattr(handover, "available_mib", lambda: 17000)
        h.last_chat = time.monotonic() - 300
        assert await h.borrow(m.fleet)
        assert m.manage.call_args.args[0]["suspend"]
        assert h.suspended == token
        (tmp_path / "aimgr-parked-fleet").write_text(token)
        h = handover.Handover(m.scheduler)
        h.restore(path)
        assert h.suspended == token
        row.update(worker_state="suspended", invocation="b" * 32)
        monkeypatch.setattr(handover, "available_mib", lambda: 6000)
        await h.check_pressure()
        assert m.manage.await_count == 1
        row["invocation"] = token
        h.pressure_retry = 0
        m.manage.return_value = dict(code=0, report=dict(stopped=True))
        await h.check_pressure()
        assert m.manage.call_args.args[0] == dict(
            action="stop", target="qwen4", expected_invocation=token
        )
        assert not h.suspended and h.parked == "qwen4"

    asyncio.run(scenario())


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


def test_learned_peak_survives_reboot_only_for_matching_revision(tmp_path):
    path = tmp_path / "residency.json"
    a = gateway.Manager(registry.generate()).scheduler
    a.residency.bind(path)
    a.peaks["whisper"] = 9 << 30
    a.adaptive.builds["whisper"] = "release"
    a.adaptive.samples["whisper"] = {"audio-16": 9 << 30}
    a.residency.dirty = True
    asyncio.run(a.residency.save(force=True))
    b = gateway.Manager(registry.generate()).scheduler
    b.residency.bind(path)
    b.restore(tmp_path / "leases.json")
    assert b.peaks["whisper"] == 9 << 30
    assert b.adaptive.samples["whisper"] == {"audio-16": 9 << 30}
    assert not b.leases and not b.adaptive.profiles
    c = gateway.Manager(registry.generate()).scheduler
    c.manager.identities["whisper"] = "new"
    c.residency.bind(path)
    assert not c.peaks
