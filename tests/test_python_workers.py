"""Test device placement and GPU ownership without touching the host services."""

import asyncio
from types import SimpleNamespace

import pytest

import gateway
import registry


@pytest.fixture
def host(monkeypatch):
    monkeypatch.syspath_prepend(str(registry.ROOT / "src/qwen_r9700_lab"))
    import lifecycle as life
    import resources

    cfg = registry.generate()
    workers = cfg["workers"]
    active = {workers["qwen4"]["unit"]}
    fleet = {"state": "resident", "in_flight": 0, "waiting": 0}
    memory = {"mem_info_vram_total": 32, "mem_info_vram_used": 25}
    monkeypatch.setattr(resources, "current_residency", lambda cfg: {"qwen4": 25 * 2**30})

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


def test_model_storage_follows_workload_kind(host):
    drive = host.cfg["drive"]
    assert {name: row["model_dir"] for name, row in host.workers.items()
            if row["adapter"] == "python"} == {
        "clip": f"{drive}/images/clip/models/ViT-L-16-SigLIP2-384/openclip",
        "face": f"{drive}/images/face/models/insightface/buffalo_l",
        "paddle": f"{drive}/images/ocr/models/paddleocr/PP-OCRv5_mobile_det",
        "ocr": f"{drive}/images/ocr/models/easyocr",
        "minilm": f"{drive}/text/models/all-MiniLM-L6-v2",
    }
    assert len({host.workers[k]["unit"] for k in ("clip", "face", "paddle", "ocr", "minilm")}) == 5


@pytest.mark.parametrize("name", ["clip", "ocr", "face", "minilm", "paddle"])
def test_device_selection(host, name):
    req = {"target": name, "action": "start"}
    worker = host.workers[name]
    assert host.life.python_worker(req, host.cfg) == (
        worker["gpu_unit"],
        {"device": "gpu", "fallback_reason": None, "started": True},
    )
    unit, details = host.life.python_worker(dict(req, device="cpu"), host.cfg)
    assert unit == worker["unit"] and details["device"] == "cpu"
    host.active.add(worker["gpu_unit"])
    with pytest.raises(RuntimeError, match="already runs"):
        host.life.python_worker(dict(req, device="cpu"), host.cfg)
    assert host.life.python_worker(dict(req, action="stop"), host.cfg)[0] == worker["gpu_unit"]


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
    unit, details = host.life.python_worker(req, host.cfg)
    assert unit == host.workers["ocr"]["unit"]
    assert details["device"] == "cpu" and details["fallback_reason"]
    assert host.life.python_worker(dict(req, device="gpu"), host.cfg) == 75


def test_gpu_peer_budget_and_handoff(host):
    host.active.add(host.workers["clip"]["gpu_unit"])
    # No CLIP counters yet, so its full allowance stays reserved.
    assert "7680 MiB" in host.life.worker_conflict(host.cfg, "ocr")
    assert host.life.run({"target": "qwen38", "action": "handoff"}, host.cfg) == 75
    with pytest.raises(RuntimeError, match="qwen4 owns"):
        host.life.run({"target": "whisper", "action": "guard"}, host.cfg)


@pytest.mark.parametrize("name,action", [("qwen4", "start"), ("ocr", "stop")])
def test_device_flag_scope(host, name, action):
    manager = gateway.Manager(host.cfg)
    with pytest.raises(ValueError, match="--device"):
        asyncio.run(manager.manage({"target": name, "action": action, "device": "gpu"}))


def test_stop_checks_systemd_invocation(host):
    with pytest.raises(RuntimeError, match="Worker changed"):
        host.life.python_worker(
            {"target": "face", "action": "stop", "expected_invocation": "previous"},
            host.cfg,
        )


def test_learned_budget_changes_real_placement(host, tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    w = host.workers["clip"]
    req = {"target": "clip", "action": "start"}
    assert host.life.python_worker(req, host.cfg)[1]["device"] == "gpu"
    (tmp_path / "aimgr-worker-peaks.json").write_text(
        json.dumps({"clip": {"model": w["model"], "bytes": 4096 * 2**20}})
    )
    assert host.life.python_worker(req, host.cfg)[1]["device"] == "cpu"


def test_shared_transcription_budgets_and_systemd_guards(host, monkeypatch):
    import resources
    from telemetry.usage import budgets

    workers = host.workers
    assert {n for n, w in workers.items() if w["gpu_policy"] == "exclusive"} == {"qwen38"}
    assert budgets(workers, {})["whisper"] == 10240
    assert budgets(workers, {"whisper": 12 * 2**30})["whisper"] == 13824
    host.active.clear()
    host.active.add(workers["clip"]["gpu_unit"])
    host.memory["mem_info_vram_used"] = 2
    guard = dict(target="whisper", action="guard")
    assert resources.start_conflict(workers, "whisper") is None
    assert host.life.run(guard, host.cfg) == 0
    host.memory["mem_info_vram_used"] = 18
    # Unknown CLIP allocation reserves the entire 2 GiB, on top of 10+3.
    with pytest.raises(RuntimeError, match="15360 MiB"):
        host.life.run(guard, host.cfg)
    measured = {"clip": 2 * 2**30}
    monkeypatch.setattr(resources, "current_residency", lambda cfg: measured)
    assert host.life.run(guard, host.cfg) == 0
    host.active.add(workers["qwen38"]["unit"])
    with pytest.raises(RuntimeError, match="qwen38 owns"):
        host.life.run(guard, host.cfg)


def test_loading_whisper_reserves_only_its_unspent_budget(host, monkeypatch):
    import resources

    host.active.clear()
    host.active.add(host.workers["whisper"]["unit"])
    measured = {}
    monkeypatch.setattr(resources, "current_residency", lambda cfg: measured)
    req = dict(target="clip", action="start")
    host.memory["mem_info_vram_used"] = 18
    assert "15360 MiB" in host.life.worker_conflict(host.cfg, "clip")
    assert host.life.python_worker(req, host.cfg)[1]["device"] == "cpu"
    measured["whisper"] = 4 * 2**30
    assert host.life.python_worker(req, host.cfg)[1]["device"] == "gpu"
    assert host.life.run(dict(req, action="guard-worker"), host.cfg) == 0
    host.memory["mem_info_vram_used"] = 22
    assert host.life.python_worker(dict(req, device="gpu"), host.cfg) == 75
    assert host.life.run(dict(target="qwen4", action="start"), host.cfg) == 75


def test_native_resume_requires_matching_gpu_leases_and_memory(
    host, monkeypatch, tmp_path
):
    from telemetry import usage

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(usage, "current_residency", lambda cfg: {"clip": 2 << 30})
    monkeypatch.setattr(
        host.life.host_control,
        "managed_service_state",
        lambda *args: {"ActiveState": "active", "InvocationID": "live"},
    )
    check = host.life.parking.can_restore_with
    host.memory["mem_info_vram_used"] = 3
    assert check(host.cfg, ["clip"], {"clip": "live"})
    assert not check(host.cfg, ["clip"], {"clip": "old"})
    assert not check(host.cfg, ["clip", "face"], {"clip": "live"})
    host.memory["mem_info_vram_used"] = 6
    assert not check(host.cfg, ["clip"], {"clip": "live"})
    monkeypatch.setattr(usage, "current_residency", lambda cfg: {})
    assert not check(host.cfg, ["clip"], {"clip": "live"})
