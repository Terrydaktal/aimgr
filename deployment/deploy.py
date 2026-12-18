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
    sys.path.insert(0, str(HERE))
from worker_layout import directories, selected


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
            if (
                path.resolve(strict=True)
                != root.resolve() / "runtime/python-workers" / filename
            ):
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
    from api.compatibility import verify
    from registry import ROOT, checkout, generate

    config = generate()
    verify(config["workers"])
    files = {"registry.json": json.dumps(config, indent=2).encode()}
    for name in (
        "gateway.py",
        "api_routes.py",
        "frame_cache.py",
        "inspect_host.py",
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
        "adaptive.py",
        "handover.py",
        "telemetry/usage.py",
        "telemetry/startup.py",
        "telemetry/operations.py",
        "control.py",
        "registry.py",
        "pyproject.toml",
        "uv.lock",
        "deploy.py",
        "rollback.py",
        "worker_layout.py",
        "aimgr.service",
        "aimgr-worker@.service",
        "aimgr-worker-gpu@.service",
        config["legacy_unit"],
        config["workers"][config["audio"]]["unit"],
    ):
        source = {
            "control.py": "gateway",
            "gateway.py": "gateway",
            "api_routes.py": "gateway",
            "frame_cache.py": "gateway",
            "inspect_host.py": "diagnostics",
            "rollback.py": "deployment",
            "host_control.py": "workers",
            "lifecycle.py": "workers",
            "chat_backend.py": "workers",
            "adapters.py": "workers",
            "adaptive.py": "scheduler",
            "handover.py": "scheduler",
            "scheduler.py": "scheduler",
            "resources.py": "scheduler",
            "maintenance.py": "telemetry",
        }.get(name, "deployment" if name.endswith(".service") else "")
        files[name] = (HERE / source / name).read_bytes()
    for module in (
        "api/gateway_errors.py",
        "api/contracts.py",
        "api/handlers/management.py",
        "api/handlers/cache_api.py",
        "models/catalog.py",
        "workers/unit_state.py",
        "workers/parking.py",
        "scheduler/policy.py",
        "scheduler/placement.py",
        "scheduler/residency.py",
        "scheduler/admission.py",
        "scheduler/batching.py",
        "gateway/proxy.py",
        "gateway/streaming.py",
    ):
        files[Path(module).name] = (ROOT / module).read_bytes()
    files["cache_deployment.py"] = (
        ROOT / "storage/llm_cache/deployment.py"
    ).read_bytes()
    files["engines/kv_cache_store.py"] = (
        ROOT / "src/qwen_r9700_lab/kv_cache_store.py"
    ).read_bytes()
    files["cache_audit.py"] = (
        checkout("QWEN38_ROOT", "qwen3.8-r9700")
        / "src/qwen_r9700_lab/radiance_cache_audit.py"
    ).read_bytes()
    # These optional compiler caches used to disappear on every podman --rm.
    # Namespace them by both the immutable engine image and snapshot release.
    # A new peer (e.g. Qwen4) does not change this compiler ABI.
    engine = {k: config["contract"][k] for k in ("image", "runtime_abi", "files")}
    identity = hashlib.sha256(json.dumps(engine, sort_keys=True).encode()).hexdigest()[
        :24
    ]
    cache = f"/cache/runtime/aimgr-{identity}"
    files["qwen38-containers.conf"] = (
        f'[containers]\nenv=["TVM_FFI_CACHE_DIR={cache}/tvm-ffi","AMD_COMGR_CACHE_DIR={cache}/comgr"]\n'
    ).encode()
    launcher = config["contract"]["launcher"]
    files[config["legacy_unit"]] = (
        files[config["legacy_unit"]]
        .replace(b"@DIRECTORY@", str(Path(launcher).parent).encode())
        .replace(b"@LAUNCHER@", launcher.encode())
    )
    files["qualified/qwen4-radiance.service"] = (
        checkout("QWEN4_ROOT", "qwen4-r9700") / "llm/qwen4/qwen4-radiance.service"
    ).read_bytes()
    files["qualified/native.sha256"] = (
        checkout("QWEN4_ROOT", "qwen4-r9700") / "llm/qwen4/native.sha256"
    ).read_bytes()
    files["profiles.json"] = (HERE / "configs/profiles.json").read_bytes()
    files["radiance_backend.py"] = (
        ROOT / "src/qwen_r9700_lab/radiance_backend.py"
    ).read_bytes()
    files["engines/radiance_cache_residency.py"] = (
        ROOT / "src/qwen_r9700_lab/radiance_cache_residency.py"
    ).read_bytes()
    payload, releases = worker_payload(ROOT, config)
    files.update(payload)
    for name, payload in files.items():
        if name.endswith(".service"):
            files[name] = (
                payload.replace(b"@DRIVE@", config["drive"].encode())
                .replace(b"@LEGACY@", config["legacy"].encode())
                .replace(b"@AUDIO@", config["audio"].encode())
            )
    files["build-manifest.json"] = json.dumps(
        {
            "schema": 1,
            "files": {
                name: hashlib.sha256(data).hexdigest() for name, data in files.items()
            },
            "python_workers": releases,
        },
        indent=2,
    ).encode()
    return pack(files)


def pack(files):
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


def select_release(directory):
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


def stage_worker(payload, config, name, release):
    drive = Path(config["drive"])
    services, runtime = directories(drive, name)
    folder = payload / "payload" / name
    lock = {p: (folder / p).read_bytes() for p in ("pyproject.toml", "uv.lock")}
    modules = {}
    for key in release["modules"]:
        if Path(key).name != key or not (
            key.endswith(".py") or key in {"environment", "worker-settings.json"}
        ):
            raise RuntimeError("Invalid worker module name")
        modules[key] = (folder / key).read_bytes()
    if (
        worker_identity(lock) != release["env"]
        or worker_identity(modules) != release["worker"]
        or modules["environment"] != release["env"].encode()
    ):
        raise RuntimeError(f"Changed {name} release")
    check_settings(config, name, modules["worker-settings.json"])
    env = runtime / "releases" / release["env"]
    service = services / "releases" / release["worker"]
    for directory, files in ((env, lock), (service, modules)):
        if directory.resolve() != directory:
            raise RuntimeError(f"Unexpected symlink in {directory}")
        for key, data in files.items():
            path = directory / key
            if path.is_symlink() or (path.exists() and path.read_bytes() != data):
                raise RuntimeError(f"Worker release content changed: {path}")
            if not path.exists():
                replace(path, data)
        receipt = {
            "schema": 1,
            "release": directory.name,
            "files": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
        }
        replace(
            directory / "build-manifest.json", json.dumps(receipt, indent=2).encode()
        )
    if not (env / "ready").exists():
        # Build in place. uv hardlinks identical wheel files via this drive's cache.
        sync_env(env, drive)
    python = env / ".venv/bin/python"
    run(
        "uv",
        "pip",
        "check",
        "--python",
        python,
        env=dict(os.environ, UV_CACHE_DIR=str(drive / ".cache/uv")),
    )
    imports = {
        "clip": "open_clip, cv2",
        "face": "onnx2torch, onnxruntime, cv2, skimage.transform",
        "ocr": "easyocr, cv2",
        "paddle": "paddleocr, paddle, cv2",
        "minilm": "sentence_transformers",
    }
    module = json.loads(modules["worker-settings.json"])[name]["module"]
    run(
        python,
        "-B",
        "-c",
        "import worker, torch, importlib, sys; assert torch.version.hip; "
        f"import {imports[name]}; "
        "assert callable(getattr(importlib.import_module(sys.argv[1]), sys.argv[2]))",
        module,
        name,
        cwd=service,
        env=dict(os.environ, PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True"),
    )
    replace(env / "ready", release["env"].encode())
    return service, env


def check_settings(config, name, data):
    settings = json.loads(data)
    spec = config["workers"][name]
    if (
        set(settings) != {name}
        or spec["adapter"] != "python"
        or any(
            settings[name][k] != spec[k]
            for k in ("budget_mib", "port", "model", "model_dir")
        )
        or settings[name]["gpu_pci"] != Path(config["gpu"]["sysfs"]).name
    ):
        raise RuntimeError(
            "Worker settings differ from the manager. Deploy the full manager release."
        )


def activate_workers(pairs):
    """Return a snapshot so a failed manager restart can undo all selections."""
    snapshot = {}
    try:
        for service, env in pairs:
            for directory in (env, service):
                for key in ("current", "previous"):
                    link_path = directory.parent.parent / key
                    if link_path.exists() and not link_path.is_symlink():
                        raise RuntimeError(f"Unsafe release pointer {link_path}")
                    snapshot[link_path] = (
                        link_path.readlink() if link_path.is_symlink() else None
                    )
                select_release(directory)
    except Exception:
        restore_pointers(snapshot)
        raise
    return snapshot


def restore_pointers(snapshot):
    for path, target in snapshot.items():
        if target is None:
            path.unlink(missing_ok=True)
        else:
            link(path, target)


def previous_pair(config, name):
    services, _ = directories(config["drive"], name)
    if not (services / "previous").is_symlink():
        raise RuntimeError(f"No previous independent release for {name}")
    service, env = selected(config["drive"], name, "previous")
    for directory in (service, env):
        verify_bundle(directory)
    check_settings(config, name, (service / "worker-settings.json").read_bytes())
    return service, env


def update_one(name, rollback):
    """On the AI host select one worker, leaving systemd and the manager alone."""
    import tempfile

    os.umask(0o077)
    verify_bundle(HERE)
    config = json.loads((HERE / "registry.json").read_text())
    drive = Path(config["drive"])
    if not drive.is_mount():
        raise RuntimeError("AI NVMe unavailable")
    if rollback:
        pair = previous_pair(config, name)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as archive:
                archive.extractall(tmp, filter="data")
            releases = json.loads((Path(tmp) / "worker-releases.json").read_text())
            if set(releases) != {name}:
                raise RuntimeError("Unexpected worker package")
            pair = stage_worker(Path(tmp), config, name, releases[name])
    if selected(drive, name) == pair:
        print(f"{name} already uses {pair[0].name}")
        return
    state = json.loads(subprocess.check_output([HERE / "control.py", "status", name]))[
        name
    ]
    if state["active"] or state["queued"] or state["service"] != "inactive":
        raise RuntimeError(f"Wait for {name} to unload before switching releases")
    activate_workers([pair])
    print(f"Selected {name} service {pair[0].name} with runtime {pair[1].name}")


def deploy_one(name, rollback):
    from registry import ROOT, generate

    config = generate()
    if config["workers"].get(name, {}).get("adapter") != "python":
        raise ValueError("Specify an image or text worker from the registry")
    mode = "rollback-worker" if rollback else "install-worker"
    data = b"" if rollback else pack(worker_payload(ROOT, config, only=name)[0])
    run(
        "ssh",
        "-o",
        "BatchMode=yes",
        "ai",
        f"cd .local/share/aimgr/current && python3 deploy.py {mode} {name}",
        input=data,
    )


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
            or info.get("jobs")
            or info.get("frame_cache", {}).get("leases")
            or info.get("handover", {}).get("waiting_chat")
            or info.get("draining")
            or any(
                row["active"] or row.get("queued") for row in info["workers"].values()
            )
        ):
            raise RuntimeError("Gateway in use")

    if not prepare:
        check_idle()
    sync_env(HERE, home)
    run(HERE / ".venv/bin/python", "-c", "import gateway, lifecycle", cwd=HERE)
    releases = json.loads((HERE / "worker-releases.json").read_text())
    staged = [
        stage_worker(HERE, config, name, release) for name, release in releases.items()
    ]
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
    # Only activate against a fully qualified engine. No implicit container restart.
    profile = config["profiles"]["qwen4"]
    root4 = drive / "llm/qwen"
    version = profile["release"]
    # A candidate can be staged before switching a live unit. Activation
    # still requires the exact installed service definition.
    service_dir = root4 / "services/qwen4/releases" / version if prepare else units
    if (service_dir / profile["unit"]).read_bytes() != (
        HERE / "qualified/qwen4-radiance.service"
    ).read_bytes():
        raise RuntimeError(
            "Installed Qwen4 unit differs from qualified inference release"
        )
    for record in (HERE / "qualified/native.sha256").read_text().splitlines():
        expected, filename = record.split()
        area = "services" if filename == "radiance.yaml" else "runtime"
        path = root4 / area / "qwen4/releases" / version / filename
        if (
            Path(filename).name != filename
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise RuntimeError(f"Qualified engine file changed: {filename}")
    if prepare:
        return
    for name, release in releases.items():
        if not (root / "current").exists():
            break
        try:
            service, _ = selected(drive, name)
        except (OSError, RuntimeError):
            continue
        if service.name != release["worker"]:
            spec = config["workers"][name]
            states = subprocess.check_output(
                [
                    "systemctl",
                    "--user",
                    "show",
                    "-p",
                    "ActiveState",
                    "--value",
                    spec["unit"],
                    spec["gpu_unit"],
                ],
                text=True,
            ).split()
            if len(states) != 2 or not set(states) <= {"inactive", "failed"}:
                raise RuntimeError(
                    f"Wait for {name} to unload before replacing its deployment"
                )
    check_idle()
    old = current.resolve() if current.exists() else None
    from rollback import Snapshot

    backup = Snapshot(
        [
            root / "previous",
            current,
            home / ".config/aimgr/registry.json",
            home / ".local/bin/aimgr",
            *[units / u.name for u in HERE.glob("*.service")],
            *[
                units / (w["unit"] + ".d") / "10-aimgr.conf"
                for w in config["workers"].values()
                if w["adapter"] == "systemd-fleet"
            ],
        ]
    )
    snapshot = {}
    try:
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
        snapshot = activate_workers(staged)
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
        from inspect_host import doctor

        report = doctor(config, list(config["workers"]))
        if not report["ok"]:
            raise RuntimeError(f"Post-deployment checks failed: {report['checks']}")
    except Exception:
        restore_pointers(snapshot)
        backup.restore()
        if old and old != HERE:
            run("systemctl", "--user", "daemon-reload")
            run("systemctl", "--user", "restart", "aimgr.service")
        raise

    if keep_releases:
        return
    # A failed cleanup must never roll back a healthy deployment.
    from maintenance import prune

    try:
        units = [
            spec[field]
            for spec in config["workers"].values()
            if spec["adapter"] == "python"
            for field in ("unit", "gpu_unit")
        ]
        states = subprocess.check_output(
            ["systemctl", "--user", "show", "-p", "ActiveState", "--value", *units],
            text=True,
        ).split()
        prune(
            root,
            config,
            workers_idle=len(states) == len(units)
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
    if len(args) == 2 and args[0] in ("--worker", "--rollback-worker"):
        deploy_one(args[1], args[0] == "--rollback-worker")
    elif len(args) == 2 and args[0] in ("install-worker", "rollback-worker"):
        update_one(args[1], args[0] == "rollback-worker")
    elif (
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
        raise SystemExit(
            "Usage: deploy.py [--prepare | --keep-releases | --worker NAME | --rollback-worker NAME]"
        )
