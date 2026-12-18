"""Install an allowlisted release via SSH. Never restart a model worker."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if HERE.name == "deployment":
    HERE = HERE.parent


def worker_identity(files):
    """Bind all executable modules and their model settings to a release."""
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]


# Source locations are fixed by the worker ID. A model setting must never
# nominate an arbitrary file outside its own checkout.
MODEL_SOURCES = {
    "clip": ("image-inference", "clip/siglip.py"),
    "face": ("image-inference", "face/buffalo.py"),
    "ocr": ("image-inference", "ocr/easyocr/easy.py"),
    "paddle": ("image-inference", "ocr/paddleocr/paddle_text.py"),
    "minilm": ("text-inference", "minilm/minilm.py"),
}


def model_source(root, name, filename):
    repo, relative = MODEL_SOURCES[name]
    if Path(relative).name != filename:
        raise ValueError(f"Invalid model module in source manifest: {name}")
    variable = repo.upper().replace("-", "_") + "_ROOT"
    checkout = Path(os.environ.get(variable, root.parent / repo)).expanduser().resolve()
    source = checkout / relative
    if source.resolve(strict=True) != source or not source.is_file():
        raise ValueError(f"Unsafe model path for {name}")
    return source


def worker_files(root, config, only=None):
    """Return one isolated source payload and one locked project per worker."""
    src = root / "runtime/python-workers"
    manifest = json.loads((src / "sources.json").read_text())
    workers = {k: w for k, w in config["workers"].items() if w["adapter"] == "python"}
    if (
        not isinstance(manifest, dict)
        or manifest.get("common") != ["worker.py", "worker_progress.py"]
        or not isinstance(manifest.get("models"), dict)
        or set(manifest["models"]) != workers.keys()
    ):
        raise ValueError("Invalid inference worker source manifest")
    result = {}
    for name, spec in workers.items():
        if only and name != only:
            continue
        model = manifest["models"][name]
        if (
            not isinstance(model, str)
            or not model.endswith(".py")
            or not model[:-3].isidentifier()
            or model.startswith("test_")
            or model in manifest["common"]
        ):
            raise ValueError("Invalid model module in source manifest")
        sources = {}
        for filename in manifest["common"]:
            path = src / filename
            if path.resolve(strict=True) != root.resolve() / "runtime/python-workers" / filename:
                raise ValueError(f"Unsafe shared worker source: {filename}")
            sources[filename] = path.read_bytes()
        path = model_source(root, name, model)
        sources[model] = path.read_bytes()
        folder = path.parent
        settings = {k: spec[k] for k in ("budget_mib", "port", "model", "model_dir")}
        settings.update(gpu_pci=Path(config["gpu"]["sysfs"]).name, module=model[:-3])
        sources["worker-settings.json"] = json.dumps(
            {name: settings}, sort_keys=True
        ).encode()
        lock = {}
        for filename in ("pyproject.toml", "uv.lock"):
            file = folder / filename
            if file.is_symlink():
                raise ValueError("Worker dependency inputs must belong to the model")
            lock[filename] = file.read_bytes()
        sources["environment"] = worker_identity(lock).encode()
        result[name] = sources, lock
    return result


def worker_payload(root, config, only=None):
    files, releases = {}, {}
    for name, (sources, lock) in worker_files(root, config, only).items():
        releases[name] = {
            "worker": worker_identity(sources),
            "env": worker_identity(lock),
            "modules": sorted(sources),
        }
        files.update(
            {f"payload/{name}/{file}": data for file, data in (sources | lock).items()}
        )
    if not releases:
        raise ValueError("No matching Python worker")
    files["worker-releases.json"] = json.dumps(releases, indent=2).encode()
    return files, releases


def bundle():
    from registry import ROOT, generate

    config = generate()
    files = {"registry.json": json.dumps(config, indent=2).encode()}
    for name in (
        "gateway.py",
        "vision_cache.py",
        "lifecycle.py",
        "host_control.py",
        "resources.py",
        "chat_backend.py",
        "adapters.py",
        "maintenance.py",
        "telemetry/__init__.py",
        "telemetry/hub.py",
        "telemetry/gpu_sampler.py",
        "telemetry/cache.py",
        "telemetry/hardware.py",
        "telemetry/history.py",
        "telemetry/inference.py",
        "telemetry/requests.py",
        "scheduler.py",
        "handover.py",
        "telemetry/usage.py",
        "control.py",
        "registry.py",
        "pyproject.toml",
        "uv.lock",
        "deploy.py",
        "aimgr.service",
        "aimgr-vision@.service",
        "aimgr-vision-gpu@.service",
        config["legacy_unit"],
        config["workers"][config["audio"]]["unit"],
    ):
        source = {
            "control.py": "gateway", "gateway.py": "gateway",
            "vision_cache.py": "gateway",
            "host_control.py": "workers",
            "lifecycle.py": "workers", "chat_backend.py": "workers", "adapters.py": "workers",
            "handover.py": "scheduler", "scheduler.py": "scheduler", "resources.py": "scheduler",
            "maintenance.py": "telemetry",
        }.get(name, "deployment" if name.endswith(".service") else "")
        files[name] = (HERE / source / name).read_bytes()
    launcher = config["contract"]["launcher"]
    files[config["legacy_unit"]] = (
        files[config["legacy_unit"]]
        .replace(b"@DIRECTORY@", str(Path(launcher).parent).encode())
        .replace(b"@LAUNCHER@", launcher.encode())
    )
    for name in (
        "src/qwen_r9700_lab/radiance_backend.py",
        "runtime/vision/worker.py",
        "runtime/vision/uv.lock",
        "runtime/vision/pyproject.toml",
    ):
        files[name if name.startswith("runtime/") else Path(name).name] = (
            ROOT / name
        ).read_bytes()
    files["engines/radiance_cache_residency.py"] = (
        ROOT / "src/qwen_r9700_lab/radiance_cache_residency.py"
    ).read_bytes()
    env_id = hashlib.sha256(
        files["runtime/vision/pyproject.toml"] + files["runtime/vision/uv.lock"]
    ).hexdigest()[:16]
    worker_id = hashlib.sha256(files["runtime/vision/worker.py"]).hexdigest()[:16]
    files["vision-release.json"] = json.dumps(
        {"env": env_id, "worker": worker_id}
    ).encode()
    for name in ("aimgr-vision@.service", "aimgr-vision-gpu@.service"):
        files[name] = (
            files[name]
            .replace(b"@ENV@", env_id.encode())
            .replace(b"@WORKER@", worker_id.encode())
        )
    for name, payload in files.items():
        if name.endswith(".service"):
            files[name] = (
                payload.replace(b"@DRIVE@", config["drive"].encode())
                .replace(b"@SHARED@", config["shared"].encode())
                .replace(b"@LEGACY@", config["legacy"].encode())
                .replace(b"@AUDIO@", config["audio"].encode())
            )
    files["build-manifest.json"] = json.dumps(
        {
            "schema": 1,
            "files": {
                name: hashlib.sha256(data).hexdigest() for name, data in files.items()
            },
            "vision": {"worker": worker_id, "env": env_id},
        },
        indent=2,
    ).encode()
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as tar:
        for name, data in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            entry.mode = 0o700 if name == "control.py" else 0o600
            tar.addfile(entry, io.BytesIO(data))
    return archive.getvalue()


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def replace(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".new")
    tmp.write_bytes(data)
    tmp.replace(path)


def link(path, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not path.is_symlink():
        raise RuntimeError(f"Refusing to replace {path}")
    tmp = path.with_name(path.name + ".new")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target)
    tmp.replace(path)


def select_shared(directory):
    """Index deployed code by release. Systemd still uses immutable paths."""
    parent = directory.parent.parent
    current = parent / "current"
    if current.resolve() == directory:
        return
    if current.exists():
        if not current.is_symlink() or current.resolve().parent != directory.parent:
            raise RuntimeError(f"Unsafe release pointer {current}")
        link(parent / "previous", current.readlink())
    link(current, directory.relative_to(parent))


def verify_bundle(directory):
    receipt = json.loads((directory / "build-manifest.json").read_text())
    for name, expected in receipt["files"].items():
        path = directory / name
        if (
            path.resolve() != path
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise RuntimeError(f"Changed manager release file {name}")


def sync_env(project, cache_root):
    """Keep each release and its unpacked wheels on the same filesystem."""
    cache = cache_root / ".cache/uv"
    cache.mkdir(parents=True, exist_ok=True)
    target = project / ".venv"
    if cache.stat().st_dev != (target if target.exists() else project).stat().st_dev:
        raise RuntimeError(f"Cannot hardlink between {cache} and {target}")
    env = dict(
        os.environ,
        UV_CACHE_DIR=str(cache),
        UV_LINK_MODE="hardlink",
        UV_PROJECT_ENVIRONMENT=str(target),
    )
    run("uv", "sync", "--frozen", "--no-dev", cwd=project, env=env)


def install(*, prepare=False, keep_releases=False):
    os.umask(0o077)
    verify_bundle(HERE)
    home = Path.home()
    config = json.loads((HERE / "registry.json").read_text())
    drive = Path(config["drive"])
    if not drive.is_mount():
        raise RuntimeError("AI NVMe unavailable")
    root = home / ".local/share/aimgr"
    units = home / ".config/systemd/user"
    current = root / "current"

    def check_idle():
        if (
            not current.exists()
            or subprocess.run(
                ["systemctl", "--user", "is-active", "--quiet", "aimgr.service"],
                check=False,
            ).returncode
        ):
            return
        info = json.loads(subprocess.check_output([current / "control.py", "metrics"]))
        if (
            info.get("transition")
            or info.get("handover", {}).get("waiting_chat")
            or info.get("draining")
            or any(
                row["active"] or row.get("queued") for row in info["workers"].values()
            )
        ):
            raise RuntimeError("Gateway in use")

    check_idle()
    sync_env(HERE, home)
    run(HERE / ".venv/bin/python", "-c", "import gateway, lifecycle", cwd=HERE)
    release = json.loads((HERE / "vision-release.json").read_text())
    base = drive / config["shared"] / "runtime/vision-rocm"
    vision = base / "releases" / release["env"]
    inputs = {
        name: (HERE / "runtime/vision" / name).read_bytes()
        for name in ("pyproject.toml", "uv.lock")
    }
    if (vision / "ready").exists() and any(
        (vision / k).read_bytes() != v for k, v in inputs.items()
    ):
        raise RuntimeError("Vision environment lock mismatch")
    if not (vision / "ready").exists():
        for name, data in inputs.items():
            replace(vision / name, data)
        # Console scripts embed the absolute environment path. Build each
        # release in place, sharing wheel contents via the drive's uv cache.
        sync_env(vision, drive)
    run(
        vision / ".venv/bin/python",
        "-c",
        "import torch, easyocr, open_clip, onnx2torch, onnxruntime, sentence_transformers; assert torch.version.hip",
        cwd=vision,
    )
    run(
        vision / ".venv/bin/python",
        "-c",
        "import torch, paddleocr, paddle",
        cwd=vision,
        env=dict(os.environ, PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True"),
    )
    replace(vision / "ready", release["env"].encode())
    # One executable for the shared runtime. Weights stay in each model store.
    dest = (
        drive
        / config["shared"]
        / "services/vision/releases"
        / release["worker"]
        / "worker.py"
    )
    code = (HERE / "runtime/vision/worker.py").read_bytes()
    if dest.exists() and dest.read_bytes() != code:
        raise RuntimeError("Vision release content changed")
    if not dest.exists():
        replace(dest, code)
    for directory, files in ((vision, inputs), (dest.parent, {"worker.py": code})):
        receipt = {
            "schema": 1,
            "release": directory.name,
            "files": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
        }
        replace(
            directory / "build-manifest.json", json.dumps(receipt, indent=2).encode()
        )
    from lifecycle import run as operation

    operation(
        {"action": "verify", "target": config["legacy"]},
        json.loads((HERE / "registry.json").read_text()),
    )
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        for unit in HERE.glob("*.service"):
            (Path(tmp) / unit.name).write_text(
                unit.read_text().replace("%h/.local/share/aimgr/current", str(HERE))
            )
        run("systemd-analyze", "--user", "verify", *Path(tmp).glob("*.service"))
    if prepare:
        return
    check_idle()
    old = current.resolve() if current.exists() else None
    if old and old != HERE:
        link(root / "previous", old)
    for unit in HERE.glob("*.service"):
        replace(units / unit.name, unit.read_bytes())
    for name, spec in config["workers"].items():
        if spec["adapter"] == "systemd-fleet":
            replace(
                units / (spec["unit"] + ".d") / "10-aimgr.conf",
                f"[Service]\nExecStartPre=/usr/bin/python3 %h/.local/share/aimgr/current/lifecycle.py guard {name}\n".encode(),
            )
    (home / ".local/state/aimgr").mkdir(parents=True, exist_ok=True)
    link(current, HERE)
    link(home / ".config/aimgr/registry.json", current / "registry.json")
    link(home / ".local/bin/aimgr", current / "control.py")
    run("systemctl", "--user", "daemon-reload")
    run("systemctl", "--user", "enable", "aimgr.service")
    try:
        run(
            "systemctl",
            "--user",
            "restart" if old != HERE else "start",
            "aimgr.service",
        )
        import time

        for _ in range(50):
            time.sleep(0.1)
            if not subprocess.run(
                [current / "control.py", "metrics"],
                capture_output=True,
                timeout=3,
                check=False,
            ).returncode:
                break
        else:
            raise RuntimeError("Manager did not become ready")
        if config["gpu"].get("sysfs"):
            # A successful upgrade must resume the GPU history writer.
            for _ in range(10):
                report = json.loads(
                    subprocess.check_output(
                        [current / "control.py", "telemetry", config["legacy"]],
                        timeout=4,
                    )
                )
                if report.get("history_active") and report.get("hardware"):
                    break
                time.sleep(0.3)
            else:
                raise RuntimeError("Hardware history handover failed")
    except Exception:
        if old and old != HERE:
            link(current, old)
            for unit in old.glob("*.service"):
                replace(units / unit.name, unit.read_bytes())
            run("systemctl", "--user", "daemon-reload")
            run("systemctl", "--user", "restart", "aimgr.service")
        raise

    select_shared(vision)
    select_shared(dest.parent)
    if keep_releases:
        return
    # A failed cleanup must never roll back a healthy deployment.
    from maintenance import prune

    try:
        units = [
            spec[field]
            for spec in config["workers"].values()
            if spec["kind"] == "vision"
            for field in ("unit", "gpu_unit")
        ]
        states = subprocess.check_output(
            ["systemctl", "--user", "show", "-p", "ActiveState", "--value", *units],
            text=True,
        ).split()
        prune(
            root,
            config,
            vision_idle=len(states) == len(units)
            and all(s in ("inactive", "failed") for s in states),
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        print("Release cleanup deferred", exc, file=sys.stderr)


if __name__ == "__main__":
    args = sys.argv[1:]
    if (
        args
        and args[0] == "install"
        and args[1:] in ([], ["--prepare"], ["--keep-releases"])
    ):
        install(prepare="--prepare" in args, keep_releases="--keep-releases" in args)
    elif args in ([], ["--prepare"], ["--keep-releases"]):
        data = bundle()
        name = hashlib.sha256(data).hexdigest()[:16]
        dest = f".local/share/aimgr/releases/{name}"
        run(
            "ssh",
            "-o",
            "BatchMode=yes",
            "ai",
            f"mkdir -p {dest} && cd {dest} && tar xf - && python3 deploy.py install {' '.join(args)}",
            input=data,
        )
        print("Prepared" if "--prepare" in args else "Installed", name)
    else:
        raise SystemExit("Run deploy.py without arguments from the desktop")
