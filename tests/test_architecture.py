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
        (tmp_path / "drive", "shared/runtime/vision-rocm/releases/vision"),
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

    # Keep old clients compatible without requiring client sources on the host.
    assert (
        cfg["profiles"]
        == radiance_backend.pi_backend_profiles(registry.ROOT)["backends"]
    )
    assert cfg["contract"] == radiance_backend.legacy_contract(registry.ROOT)
    with tarfile.open(fileobj=io.BytesIO(deploy.bundle())) as bundle:
        assert "pi_model_backend.py" not in bundle.getnames()
        assert {
            "chat_backend.py",
            "host_control.py",
            "engines/radiance_cache_residency.py",
            "adapters.py",
            "registry.json",
            "maintenance.py",
        } <= set(bundle.getnames())
        assert json.load(bundle.extractfile("registry.json")) == cfg
        assert cfg["shared"] == "shared"
        for unit in ("aimgr-vision@.service", "aimgr-vision-gpu@.service"):
            contents = bundle.extractfile(unit).read().decode()
            for path in ("runtime/vision-rocm/releases/", "services/vision/releases/"):
                assert f'{cfg["drive"]}/shared/{path}' in contents
            assert "containers/shared" not in contents
    assert all(row["adapter"] in adapters.TYPES for row in cfg["workers"].values())


def test_adapter_identity():
    worker = registry.generate()["workers"]["face"]
    face = adapters.Vision("face", worker)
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
        (item / "vision-release.json").write_text(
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
        tmp_path / "drive" / cfg["shared"] / "runtime/vision-rocm/releases" / ("a" * 16)
    )
    env.mkdir(parents=True)
    (env / "ready").touch()
    worker = (
        tmp_path
        / "drive"
        / cfg["shared"]
        / "services/vision/releases"
        / entries[3].name
    )
    worker.mkdir(parents=True)
    (worker / "worker.py").touch()
    for path in [env, worker]:
        os.utime(path, (1, 1))
    assert not maintenance.plan(tmp_path, cfg, vision_idle=True, now=3600)
    assert not maintenance.plan(tmp_path, cfg, vision_idle=False)
    assert maintenance.plan(tmp_path, cfg, vision_idle=True) == [entries[3], worker]
    maintenance.prune(tmp_path, cfg, vision_idle=True)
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


def test_shared_release_selection(tmp_path):
    a, b = (tmp_path / "releases" / name for name in ("a", "b"))
    for item in (a, b):
        item.mkdir(parents=True)
        deploy.select_shared(item)
    deploy.select_shared(b)
    assert (tmp_path / "previous").resolve() == a
    assert (tmp_path / "current").resolve() == b


@pytest.mark.parametrize("extra", ["../gateway.py", "worker.py", "test_worker.py"])
def test_reject_invalid_worker_modules(tmp_path, extra):
    source = tmp_path / "runtime/python-workers"
    source.mkdir(parents=True)
    (source / "sources.json").write_text(json.dumps({
        "common": ["worker.py", "worker_progress.py"], "models": {"clip": extra},
    }))
    with pytest.raises(ValueError, match="manifest"):
        deploy.worker_files(tmp_path, {"workers": {"clip": {"adapter": "python"}}})
