"""Check deployment policy without a GPU, a running manager, SSH or systemd."""

import asyncio
import io
import json
import os
import tarfile

import adapters
import maintenance
import pytest

import deploy
import gateway
import registry


def test_deploy_uses_per_filesystem_uv_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("UV_CACHE_DIR", "/data/.cache/uv")
    monkeypatch.setenv("UV_LINK_MODE", "copy")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/unrelated")
    calls = []
    monkeypatch.setattr(deploy, "run", lambda *args, **kw: calls.append((args, kw)))
    for root, relative in [
        (tmp_path / "home", ".local/share/aimgr/releases/manager"),
        (tmp_path / "drive", "images/clip/runtime/releases/workers"),
    ]:
        project = root / relative
        project.mkdir(parents=True)
        deploy.sync_env(project, root)
        args, options = calls.pop()
        assert args == ("uv", "sync", "--frozen", "--no-dev")
        assert options["cwd"] == project
        assert options["env"]["UV_CACHE_DIR"] == str(root / ".cache/uv")
        assert options["env"]["UV_PROJECT_ENVIRONMENT"] == str(project / ".venv")
        assert options["env"]["UV_LINK_MODE"] == "hardlink"
    assert os.environ["UV_CACHE_DIR"] == "/data/.cache/uv"
    assert os.environ["UV_LINK_MODE"] == "copy"
    assert os.environ["UV_PROJECT_ENVIRONMENT"] == "/unrelated"


@pytest.mark.engine
def test_manager_bundle_and_client_contract():
    cfg = registry.generate()
    from qwen_r9700_lab import radiance_backend

    # The engine supplies readiness and drain hooks. Only the manager can
    # own the host operations, including in the portable SSH controller.
    controller = radiance_backend.Controller
    for method in ("start", "stop", "detach", "execute", "service_state", "inspect"):
        assert getattr(controller, method) is getattr(
            radiance_backend._host.RadianceOperation, method
        )
    # Keep old clients compatible without requiring client sources on the host.
    assert (
        cfg["profiles"]
        == radiance_backend.pi_backend_profiles(registry.pi_root())["backends"]
    )
    assert cfg["contract"] == radiance_backend.legacy_contract(registry.pi_root() / "launchers/radiance")
    with tarfile.open(fileobj=io.BytesIO(deploy.bundle())) as bundle:
        assert "pi_model_backend.py" not in bundle.getnames()
        assert "engines/kv_cache_store.py" in bundle.getnames()
        assert not any(n.startswith("qwen_r9700_lab/") for n in bundle.getnames())
        assert {
            "chat_backend.py",
            "host_control.py",
            "engines/radiance_cache_residency.py",
            "telemetry/startup.py",
            "parking.py",
            "residency.py",
            "adapters.py",
            "registry.json",
            "maintenance.py",
        } <= set(bundle.getnames())
        assert json.load(bundle.extractfile("registry.json")) == cfg
        assert "shared" not in cfg
        for unit in ("aimgr-worker@.service", "aimgr-worker-gpu@.service"):
            contents = bundle.extractfile(unit).read().decode()
            assert "/aimgr/current/worker_layout.py %i" in contents
            assert "/shared/" not in contents
    assert all(row["adapter"] in adapters.TYPES for row in cfg["workers"].values())


def test_adapter_identity():
    worker = registry.generate()["workers"]["face"]
    face = adapters.PythonWorker("face", worker)
    with pytest.raises(ValueError, match="Unexpected"):
        face.read({"model": "wrong", "device": "gpu"}, {"unit": worker["gpu_unit"]})
    assert (
        face.read(
            {"model": worker["model"], "device": "gpu", "busy": True},
            {"unit": worker["gpu_unit"]},
        )
        == "generating"
    )
    assert (
        adapters.Whisper("w", {}).read({"loaded": False, "gpu_busy": False}, {})
        == "unloaded"
    )
    assert (
        adapters.Fleet("f", {"model": "f"}).read(
            {"models": [{"id": "f", "state": "cold", "in_flight": 0, "waiting": 0}]}, {}
        )
        == "unloaded"
    )


def test_release_retention(tmp_path):
    cfg = registry.generate()
    cfg["drive"] = str(tmp_path / "drive")

    def release(n):
        item = tmp_path / "releases" / f"{n:016x}"
        item.mkdir(parents=True)
        (item / "registry.json").write_text(json.dumps(cfg))
        for name in ("aimgr.service", "gateway.py", "deploy.py", "control.py"):
            (item / name).touch()
        (item / "worker-release.json").write_text(
            json.dumps({"worker": f"{n:016x}", "env": "a" * 16})
        )
        os.utime(item, (n, n))
        return item

    entries = [release(n) for n in range(6)]
    (tmp_path / "current").symlink_to(entries[0])
    (tmp_path / "previous").symlink_to(entries[1])
    (entries[2] / ".keep").touch()
    os.utime(entries[2], (2, 2))
    env = (
        tmp_path / "drive" / "shared" / "runtime/python-workers/releases" / ("a" * 16)
    )
    env.mkdir(parents=True)
    (env / "ready").touch()
    worker = (
        tmp_path
        / "drive"
        / "shared"
        / "services/python-workers/releases"
        / entries[3].name
    )
    worker.mkdir(parents=True)
    (worker / "worker.py").touch()
    for path in [env, worker]:
        os.utime(path, (1, 1))
    assert not maintenance.plan(tmp_path, cfg, workers_idle=True, now=3600)
    assert not maintenance.plan(tmp_path, cfg, workers_idle=False)
    assert maintenance.plan(tmp_path, cfg, workers_idle=True) == [entries[3], worker]
    maintenance.prune(tmp_path, cfg, workers_idle=True)
    assert env.exists() and not worker.exists() and not entries[3].exists()
    assert all(entries[i].exists() for i in (0, 1, 2, 4, 5))


@pytest.mark.parametrize(
    "outcome", ["healthy", "failed", "busy", "pinned", "queued", "replaced"]
)
def test_promote(monkeypatch, outcome):
    async def scenario():
        m = gateway.Manager(registry.generate())
        s = m.scheduler
        name = "ocr"
        s.changed(
            name,
            {"device": "cpu", "started": True, "InvocationID": "old"},
            outcome != "pinned",
        )
        if outcome == "queued":
            m.metrics[name]["queued"] = 1
        calls = []

        async def inspect(n):
            if not calls:
                return {
                    "device": "cpu",
                    "worker_state": "ready",
                    "invocation": "external" if outcome == "replaced" else "old",
                }
            return {
                "device": "gpu",
                "worker_state": "failed" if outcome == "failed" else "ready",
                "invocation": "new",
            }

        async def execute(req):
            calls.append(req["action"])
            if outcome == "busy":
                return {"code": 75, "report": {"reason": "GPU busy"}}
            if req["action"] == "promote":
                assert req["expected_invocation"] == "old"
                return {
                    "code": 0,
                    "report": {"started": True, "device": "gpu", "InvocationID": "new"},
                }
            assert req["device"] == "cpu"
            return {
                "code": 0,
                "report": {
                    "started": True,
                    "device": "cpu",
                    "InvocationID": "restored",
                },
            }

        monkeypatch.setattr(gateway, "execute", execute)
        monkeypatch.setattr(m, "inspect", inspect)
        s.residency.observe(name,"cpu",64,True)
        s.retry_at[name] = 0
        await s.expire()
        if outcome in ("pinned", "queued", "replaced"):
            assert not calls
        else:
            assert calls == (
                ["promote", "start"] if outcome == "failed" else ["promote"]
            )
            assert (
                s.leases[name]["id"]
                == {"healthy": "new", "failed": "restored", "busy": "old"}[outcome]
            )
        assert not m.transition

    asyncio.run(scenario())


def test_bounded_events(tmp_path):
    maintenance.open_log(tmp_path, {"log_mib": 1, "log_backups": 2})
    handler = maintenance.LOG.handlers[-1]
    try:
        handler.maxBytes = 200
        for _ in range(12):
            maintenance.event("clip", "inference", code=200)
        assert len(list(tmp_path.iterdir())) == 3
        assert set(json.loads((tmp_path / "events.jsonl").read_text())) == {
            "worker",
            "operation",
            "code",
            "elapsed_ms",
            "device",
            "automatic",
            "time",
        }
    finally:
        maintenance.LOG.removeHandler(handler)
        handler.close()


@pytest.mark.engine
def test_bundle_detects_modified_files(tmp_path):
    with tarfile.open(fileobj=io.BytesIO(deploy.bundle())) as archive:
        archive.extractall(tmp_path, filter="data")
    deploy.verify_bundle(tmp_path)
    (tmp_path / "gateway.py").write_text("changed")
    with pytest.raises(RuntimeError, match="gateway.py"):
        deploy.verify_bundle(tmp_path)


def test_release_selection(tmp_path):
    a, b = (tmp_path / "releases" / name for name in ("a", "b"))
    for item in (a, b):
        item.mkdir(parents=True)
        deploy.select_release(item)
    deploy.select_release(b)
    assert (tmp_path / "previous").resolve() == a
    assert (tmp_path / "current").resolve() == b


@pytest.mark.engine
def test_worker_bundle_carries_only_model_settings(tmp_path):
    with tarfile.open(fileobj=io.BytesIO(deploy.bundle())) as archive:
        archive.extractall(tmp_path, filter="data")
    deploy.verify_bundle(tmp_path)
    releases = json.loads((tmp_path / "worker-releases.json").read_text())
    config = registry.generate()
    assert set(releases) == {key for key, row in config["workers"].items() if row["adapter"] == "python"}
    assert len({v["env"] for v in releases.values()}) == len(releases)
    for name, release in releases.items():
        source = tmp_path / "payload" / name
        modules = {key: (source / key).read_bytes() for key in release["modules"]}
        assert deploy.worker_identity(modules) == release["worker"]
        assert modules["environment"].decode() == release["env"]
        settings = json.loads(modules["worker-settings.json"])
        assert set(settings) == {name}
        spec = settings[name]
        assert spec["model_dir"] == config["workers"][name]["model_dir"]
        assert set(modules) == {"worker.py", "worker_progress.py", spec["module"]+".py",
                                "worker-settings.json", "environment"}
        for key, data in modules.items():
            changed = {**modules, key: data + b" "}
            assert deploy.worker_identity(changed) != release["worker"]
    (source / "worker-settings.json").write_text("{}")
    with pytest.raises(RuntimeError, match="worker-settings.json"):
        deploy.verify_bundle(tmp_path)


@pytest.mark.parametrize("extra", ["../gateway.py", "worker.py", "test_worker.py"])
def test_reject_invalid_worker_modules(tmp_path, extra):
    source = tmp_path / "runtime/python-workers"
    source.mkdir(parents=True)
    (source / "sources.json").write_text(json.dumps({
        "common": ["worker.py", "worker_progress.py"], "models": {"clip": extra},
    }))
    with pytest.raises(ValueError, match="manifest"):
        deploy.worker_files(tmp_path, {"workers": {"clip": {"adapter": "python"}}})


@pytest.mark.engine
def test_worker_update_rollback_and_retention(tmp_path, monkeypatch):
    cfg = registry.generate()
    cfg["drive"] = str(tmp_path / "drive")
    cfg["retention"]["keep"] = 2
    monkeypatch.setattr(deploy, "run", lambda *args, **kwargs: None)
    original = deploy.worker_files

    def stage(name, n):
        def modified(root, config, only):
            payload = original(root, config, only)
            sources, lock = payload[name]
            lock["pyproject.toml"] += f"\n# release {n}\n".encode()
            sources["environment"] = deploy.worker_identity(lock).encode()
            return payload

        monkeypatch.setattr(deploy, "worker_files", modified)
        files, releases = deploy.worker_payload(registry.ROOT, cfg, only=name)
        assert set(releases) == {name}
        for key, data in files.items():
            assert key == "worker-releases.json" or key.startswith(f"payload/{name}/")
            deploy.replace(tmp_path / key, data)
        pair = deploy.stage_worker(tmp_path, cfg, name, releases[name])
        for path in pair:
            os.utime(path, (n, n))
        return pair

    first = stage("clip", 1)
    other = stage("face", 1)
    deploy.activate_workers([first, other])
    with pytest.raises(RuntimeError, match="No previous"):
        deploy.previous_pair(cfg, "clip")
    second = stage("clip", 2)
    snapshot = deploy.activate_workers([second])
    assert deploy.previous_pair(cfg, "clip") == first
    assert deploy.selected(cfg["drive"], "clip") == second
    deploy.restore_pointers(snapshot)
    assert deploy.selected(cfg["drive"], "clip") == first
    deploy.activate_workers([second])
    deploy.activate_workers([deploy.previous_pair(cfg, "clip")])
    assert deploy.selected(cfg["drive"], "clip") == first
    assert deploy.previous_pair(cfg, "clip") == second
    assert deploy.selected(cfg["drive"], "face") == other

    (tmp_path / "current").symlink_to(tmp_path / "manager")
    (tmp_path / "manager").mkdir()
    obsolete = stage("clip", 3)
    pinned = stage("clip", 4)
    (pinned[0] / ".keep").touch()
    os.utime(pinned[0], (4, 4))
    stage("clip", 5)
    stage("clip", 6)
    assert not maintenance.plan(tmp_path, cfg, workers_idle=False)
    assert set(maintenance.plan(tmp_path, cfg, workers_idle=True)) == set(obsolete)
    (second[0] / "worker.py").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="worker.py"):
        deploy.previous_pair(cfg, "clip")


@pytest.mark.parametrize("area", ["runtime", "services"])
def test_reject_stale_qwen4_release_before_deployment(area):
    unit = (
        "-v /mnt/ai/llm/qwen/runtime/qwen4/releases/new/radiance:/opt/radiance/bin/radiance:ro "
        "-v /mnt/ai/llm/qwen/services/qwen4/releases/new/radiance.yaml:/etc/radiance.yaml:ro"
    )
    profile = {"release": "new"}
    registry.verify_qwen4_release(profile, "/mnt/ai", unit)
    prefix = f"/{area}/qwen4/releases/"
    with pytest.raises(ValueError, match="configs/profiles.json"):
        registry.verify_qwen4_release(profile, "/mnt/ai", unit.replace(prefix + "new", prefix + "old"))


def test_worker_uses_only_its_declared_checkout(tmp_path, monkeypatch):
    manager = tmp_path / "aimgr"
    checkout = tmp_path / "images"
    model = checkout / "clip/siglip.py"
    model.parent.mkdir(parents=True)
    model.write_text("# synthetic worker\n")
    monkeypatch.setenv("IMAGE_INFERENCE_ROOT", str(checkout))
    assert deploy.model_source(manager, "clip", "siglip.py") == model
    with pytest.raises(ValueError, match="manifest"):
        deploy.model_source(manager, "clip", "minilm.py")
    elsewhere = tmp_path / "elsewhere.py"
    model.rename(elsewhere)
    model.symlink_to(elsewhere)
    with pytest.raises(ValueError, match="Unsafe model path"):
        deploy.model_source(manager, "clip", "siglip.py")
