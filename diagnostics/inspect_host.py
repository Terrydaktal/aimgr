"""Read-only service diagnostics. Also shipped in the immutable manager release."""

import hashlib
import json
import subprocess
import time
import urllib.request
from pathlib import Path

from worker_layout import directories, selected

ROOT = Path.home() / ".local/share/aimgr"
STATE = Path.home() / ".local/state/aimgr"
PUBLIC = "http://127.0.0.1:18000/v1/"
COMMANDS = {"models", "releases", "doctor", "storage", "logs", "benchmark"}


def run(*cmd):
    return subprocess.check_output(cmd, text=True, timeout=30).strip()


def read(path):
    return json.loads(path.read_bytes())


def size(path):
    return int(run("du", "-s", "-B1", "--", path).split()[0])


def paths(config, name):
    spec = config["workers"][name]
    drive = Path(config["drive"])
    q = drive / "llm/qwen"
    if spec["adapter"] == "python":
        services, env = directories(drive, name)
        return Path(spec["model_dir"]), services, env
    if name == config["audio"]:
        audio = drive / "transcription"
        return (
            audio / "models/faster-whisper-large-v3",
            audio / "services/transcription-server-rocm",
            audio / "runtime",
        )
    model, version = (
        ("Qwen3.8-27B-Uncensored-MXFP4-awq", "qwen3.8")
        if name == config["legacy"]
        else ("qwen4-35b-a3b-uncensored-iq4r-v4-df2", "qwen4")
    )
    return q / "models" / model, q / "services" / version, q / "runtime" / version


def fingerprint(model):
    info = sorted(
        (f.name, f.stat().st_size, f.stat().st_mtime_ns)
        for f in model.iterdir()
        if f.is_file()
    )
    return hashlib.sha256(json.dumps(info).encode()).hexdigest()[:16]


def identity(config, name):
    spec = config["workers"][name]
    model, services, env = paths(config, name)
    version = (services / "current").resolve().name
    engine = spec["adapter"]
    cfg = json.dumps(spec, sort_keys=True).encode()
    if engine == "python":
        service, runtime = selected(config["drive"], name)
        cfg = (service / "worker-settings.json").read_bytes()
        import tomllib

        packages = tomllib.loads((runtime / "uv.lock").read_text())["package"]
        engine = "torch " + next(r["version"] for r in packages if r["name"] == "torch")
    elif name == config["audio"]:
        info = next(
            (services / "env/.venv/lib").glob(
                "python*/site-packages/faster_whisper-*.dist-info"
            )
        )
        engine = info.name.removesuffix(".dist-info").replace(
            "faster_whisper-", "faster-whisper "
        )
    elif name == config["legacy"]:
        engine = (
            "Radiance vLLM "
            + read(services / "current/build-manifest.json")["source_revision"][:12]
        )
    else:
        engine = version.rsplit("-", 1)[0]
        cfg = (services / "current/radiance.yaml").read_bytes()
    return dict(
        build=version,
        engine_version=engine,
        model_revision=fingerprint(model),
        config_fingerprint=hashlib.sha256(cfg).hexdigest(),
    )


def releases(root):
    if root.name == "runtime" and root.parent.name == "transcription":
        return {"installed": [d.name for d in root.iterdir() if d.is_dir()]}
    return {
        "current": (root / "current").resolve().name
        if (root / "current").exists()
        else None,
        "previous": (root / "previous").resolve().name
        if (root / "previous").exists()
        else None,
        "installed": sorted(
            p.name for p in (root / "releases").glob("*") if p.is_dir()
        ),
    }


def fetch(route):
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        PUBLIC + route, timeout=8
    ) as reply:
        return json.load(reply)


def verify_worker(config, name, status):
    from deploy import verify_bundle

    spec = config["workers"][name]
    model, svc, env = paths(config, name)
    files = {
        "clip": ["open_clip_model.safetensors"],
        "face": ["det_10g.onnx", "w600k_r50.onnx"],
        "ocr": ["craft_mlt_25k.pth", "english_g2.pth"],
        "paddle": ["inference.json", "inference.pdiparams"],
        "minilm": ["model.safetensors"],
        "whisper": ["model.bin"],
        "qwen4": [model.name + ".rad"],
        "qwen38": [f"model-{i:05}-of-00004.safetensors" for i in range(1, 5)]
        + ["../Qwen3.8-27B-DFlash2-FP8/model.safetensors"],
    }
    for key in files[name]:
        if not (model / key).stat().st_size:
            raise ValueError(f"empty weights {key}")
    if status["worker_state"] in {"failed", "unreachable"}:
        raise ValueError(status["worker_state"])
    meta = identity(config, name)
    if spec["adapter"] == "python":
        pair = selected(config["drive"], name)
        for directory in pair:
            verify_bundle(directory)
        if not (pair[1] / ".venv/bin/python").is_file():
            raise ValueError("missing Python environment")
        if status.get("build", meta["build"]) != meta["build"]:
            raise ValueError("running build differs from selected service")
    elif name == "qwen4":
        profile = config["profiles"][name]
        if (
            meta["build"] != profile["release"]
            or (env / "current").resolve().name != profile["release"]
        ):
            raise ValueError("engine and service pointers differ from profile")
        unit = Path.home() / ".config/systemd/user" / spec["unit"]
        if unit.read_bytes() != (svc / "current" / spec["unit"]).read_bytes():
            raise ValueError("installed unit differs from qualified service")
        run("sha256sum", "--strict", "--status", "-c", svc / "current/native.sha256")
        if status["service"] == "active":
            image, pid = run(
                "podman",
                "inspect",
                "--format",
                "{{.Image}} {{.State.Pid}}",
                profile["container"],
            ).split()
            if image != profile["image"] or not (Path("/proc") / pid / "exe").samefile(
                env / "current/radiance"
            ):
                raise ValueError("running container or executable differs from pin")
    elif name == config["legacy"]:
        if status["service"] == "active":
            actual = run(
                "podman",
                "inspect",
                "--format",
                "{{.Image}}",
                config["contract"]["container"],
            )
            if actual != config["contract"]["image"]:
                raise ValueError("Running Qwen3.8 container differs from pin")
        for path, digest in config["contract"]["files"].items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
                raise ValueError(f"changed file {path}")
    elif not (svc / "current/whisper_service.py").is_file():
        raise ValueError("missing transcription service")
    return dict(state=status["worker_state"], **meta)


def doctor(cfg, names):
    from deploy import verify_bundle

    active = (ROOT / "current").resolve(strict=True)
    checks = {}

    def check(key, fn):
        try:
            checks[key] = dict(ok=True, detail=fn())
        except Exception as exc:
            checks[key] = dict(ok=False, detail=str(exc)[:300] or type(exc).__name__)

    def consistency():
        verify_bundle(active)
        if read(active / "profiles.json")["backends"] != cfg["profiles"]:
            raise ValueError("registry differs from release manifest")
        if (active / "qualified/qwen4-radiance.service").read_bytes() != (
            Path.home() / ".config/systemd/user" / cfg["profiles"]["qwen4"]["unit"]
        ).read_bytes():
            raise ValueError("native service differs from release manifest")
        if not Path(cfg["drive"]).is_mount():
            raise ValueError("AI NVMe is not mounted")
        if not (Path.home() / ".config/aimgr/registry.json").samefile(
            active / "registry.json"
        ):
            raise ValueError("stale registry")
        for unit in active.glob("*.service"):
            if (
                unit.read_bytes()
                != (Path.home() / ".config/systemd/user" / unit.name).read_bytes()
            ):
                raise ValueError(f"{unit.name} differs")
        pid = run(
            "systemctl", "--user", "show", "-p", "MainPID", "--value", "aimgr.service"
        )
        if not (Path("/proc") / pid / "cwd").samefile(active):
            raise ValueError("manager still running a different release")
        return active.name

    check("manager", consistency)

    def api():
        health = fetch("manager/health")
        if (
            not health["ok"]
            or health.get("api") != 1
            or not set(names) <= fetch("manager/workers")["workers"].keys()
        ):
            raise ValueError("incompatible manager API")
        return health["api"]

    check("api", api)
    try:
        status = json.loads(run(active / "control.py", "status"))
    except Exception as exc:
        checks["control"] = {"ok": False, "detail": str(exc)}
    else:
        for n in names:
            check(n, lambda: verify_worker(cfg, n, status[n]))
    return {
        "ok": all(item["ok"] for item in checks.values()),
        "checks": checks,
        "profiles": cfg["profiles"],
    }


def report(action, target, limit):
    cfg = read(ROOT / "current/registry.json")
    names = list(cfg["workers"]) if target == "all" else [target]
    if not set(names) <= cfg["workers"].keys():
        raise ValueError("Unknown worker")
    if action == "doctor":
        return doctor(cfg, names)
    if action == "logs":
        from collections import deque

        result = deque(maxlen=limit)
        with (STATE / "logs/events.jsonl").open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("worker") in names:
                    result.append(row)
        return list(result)
    if action == "benchmark":
        import statistics

        timings = []
        for i in range(limit + 1):
            start = time.perf_counter()
            if not fetch("manager/health")["ok"]:
                raise ValueError("manager unhealthy")
            if i:
                timings.append(round(1000 * (time.perf_counter() - start), 3))
        return dict(
            test="host loopback manager health",
            samples=len(timings),
            p50_ms=statistics.median(timings),
            p95_ms=sorted(timings)[(95 * len(timings) - 1) // 100],
            build=(ROOT / "current").resolve().name,
        )
    if action == "storage":
        drive = Path(cfg["drive"])
        roots = {
            paths(cfg, n)[0].parent.parent
            for n in names
            if n not in ("clip", "face", "paddle", "ocr")
        }
        roots.update(
            drive / "images" / cfg["workers"][n]["kind"]
            for n in names
            if n in ("clip", "face", "paddle", "ocr")
        )
        return {
            str(root / key): size(root / key)
            for root in sorted(roots)
            for key in (
                "models",
                "runtime",
                "services",
                "snapshots",
                "benchmarks",
                "logs",
                "state",
            )
            if (root / key).is_dir()
        }
    result = {"aimgr": releases(ROOT)} if action == "releases" else {}
    for name in names:
        model, svc, runtime = paths(cfg, name)
        if action == "releases":
            result[name] = dict(service=releases(svc), runtime=releases(runtime))
        else:
            result[name] = dict(
                model=cfg["workers"][name]["model"],
                path=str(model),
                bytes=size(model),
                **identity(cfg, name),
            )
            if name == "qwen38":
                draft = model.parent / "Qwen3.8-27B-DFlash2-FP8"
                result["qwen38-draft"] = dict(
                    model=draft.name,
                    path=str(draft),
                    bytes=size(draft),
                    model_revision=fingerprint(draft),
                )
    return result
