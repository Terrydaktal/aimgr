"""Test device placement and GPU ownership without touching the host services."""

import asyncio
import http.client
from types import SimpleNamespace

import pytest

import gateway
import registry


@pytest.fixture
def host(monkeypatch):
    monkeypatch.syspath_prepend(str(registry.ROOT / "src/qwen_r9700_lab"))
    import lifecycle as life

    cfg = registry.generate()
    workers = cfg["workers"]
    active = {workers["qwen4"]["unit"]}
    fleet = {"state": "resident", "in_flight": 0, "waiting": 0}
    memory = {"mem_info_vram_total": 32, "mem_info_vram_used": 25}

    def state(unit, model):
        return {"ActiveState": "active" if unit in active else "inactive"}

    monkeypatch.setattr(life.host_control, "managed_service_state", state)
    monkeypatch.setattr(
        life.host_control, "resource_number", lambda path, limit: memory[path.name] * 2**30
    )
    monkeypatch.setattr(life.chat.FleetBackend, "identity", lambda self: True)
    monkeypatch.setattr(life.chat.FleetBackend, "fleet", lambda self: fleet)
    monkeypatch.setattr(
        life, "auxiliary", lambda worker, action, **kw: (worker["unit"], kw)
    )

    return SimpleNamespace(
        cfg=cfg, workers=workers, active=active, memory=memory, fleet=fleet, life=life
    )


def test_paddle_cpu_only(host):
    spec = host.workers["paddle"]
    assert spec["model_dir"].endswith("/ocr/models/paddleocr/PP-OCRv5_mobile_det")
    assert host.workers["minilm"]["model_dir"].endswith("/text/models/all-MiniLM-L6-v2")
    req = {"target": "paddle", "action": "start"}
    assert host.life.vision(req, host.cfg)[0] == spec["unit"]
    for override in ({"device": "gpu"}, {"action": "promote"}):
        with pytest.raises(ValueError, match="only supports CPU"):
            host.life.vision(req | override, host.cfg)


@pytest.mark.parametrize("name", ["clip", "ocr", "face", "minilm"])
def test_device_selection(host, name):
    req = {"target": name, "action": "start"}
    worker = host.workers[name]
    assert host.life.vision(req, host.cfg) == (
        worker["gpu_unit"],
        {"device": "gpu", "fallback_reason": None, "started": True},
    )
    unit, details = host.life.vision(dict(req, device="cpu"), host.cfg)
    assert unit == worker["unit"] and details["device"] == "cpu"
    host.active.add(worker["gpu_unit"])
    with pytest.raises(RuntimeError, match="already runs"):
        host.life.vision(dict(req, device="cpu"), host.cfg)
    assert host.life.vision(dict(req, action="stop"), host.cfg)[0] == worker["gpu_unit"]


@pytest.mark.parametrize(
    "conflict",
    ["waiting", "in_flight", "parked", "memory", "qwen38", "whisper", "unavailable"],
)
def test_auto_falls_back_but_gpu_defers(host, conflict, monkeypatch):
    if conflict in ("waiting", "in_flight"):
        host.fleet[conflict] = 1
    elif conflict == "parked":
        host.fleet["state"] = "parked"
    elif conflict == "memory":
        host.memory["mem_info_vram_used"] = 27
    elif conflict == "unavailable":

        def unavailable(self):
            raise RuntimeError

        monkeypatch.setattr(host.life.chat.FleetBackend, "fleet", unavailable)
    else:
        host.active.add(host.workers[conflict]["unit"])
    req = {"target": "ocr", "action": "load"}
    unit, details = host.life.vision(req, host.cfg)
    assert unit == host.workers["ocr"]["unit"]
    assert details["device"] == "cpu" and details["fallback_reason"]
    assert host.life.vision(dict(req, device="gpu"), host.cfg) == 75


def test_gpu_peer_budget_and_handoff(host, monkeypatch):
    host.active.add(host.workers["clip"]["gpu_unit"])

    def loading(*args, **kwargs):
        raise ConnectionRefusedError

    monkeypatch.setattr(http.client, "HTTPConnection", loading)
    assert "7680 MiB" in host.life.vision_conflict(host.cfg, "ocr")
    assert host.life.run({"target": "qwen38", "action": "handoff"}, host.cfg) == 75
    with pytest.raises(RuntimeError, match="vision worker"):
        host.life.run({"target": "whisper", "action": "guard"}, host.cfg)


@pytest.mark.parametrize("name,action", [("qwen4", "start"), ("ocr", "stop")])
def test_device_flag_scope(host, name, action):
    manager = gateway.Manager(host.cfg)
    with pytest.raises(ValueError, match="--device"):
        asyncio.run(manager.manage({"target": name, "action": action, "device": "gpu"}))


def test_stop_checks_systemd_invocation(host):
    with pytest.raises(RuntimeError, match="Worker changed"):
        host.life.vision(
            {"target": "face", "action": "stop", "expected_invocation": "previous"},
            host.cfg,
        )


def test_learned_budget_changes_real_placement(host, tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    w = host.workers["clip"]
    req = {"target": "clip", "action": "start"}
    assert host.life.vision(req, host.cfg)[1]["device"] == "gpu"
    (tmp_path / "aimgr-vision-peaks.json").write_text(
        json.dumps({"clip": {"model": w["model"], "bytes": 4096 * 2**20}})
    )
    assert host.life.vision(req, host.cfg)[1]["device"] == "cpu"
