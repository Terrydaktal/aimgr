"""Generate aimgr deployment configuration and check the client mirror."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

if (Path(__file__).parent / "workers").is_dir():
    from workers import chat_backend
    from workers.adapters import TYPES
else:
    import chat_backend
    from adapters import TYPES

# Deployment inputs. Installed services use the packaged files only.
ROOT = Path(__file__).resolve().parent


def checkout(variable, name):
    return Path(os.environ.get(variable, ROOT.parent / name)).expanduser().resolve()


def pi_root():
    if "COHERENCE_PI_CLIENT_ROOT" in os.environ:
        return checkout("COHERENCE_PI_CLIENT_ROOT", "pi-client")
    sibling = ROOT.parent / "pi-client"
    if sibling.is_dir():
        return sibling
    return Path.home() / "repos/pi-client"


CONFIG = Path.home() / ".config/aimgr/registry.json"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def verify_qwen4_release(profile, drive, unit):
    """Require the engine's two pinned mounts to agree with Pi before deployment."""
    release = profile["release"]
    root = Path(drive) / "llm/qwen"
    mounts = set(unit.split())
    for area, filename, target in (
        ("runtime", "radiance", "/opt/radiance/bin/radiance"),
        ("services", "radiance.yaml", "/etc/radiance.yaml"),
    ):
        source = root / area / "qwen4/releases" / release / filename
        if f"{source}:{target}:ro" not in mounts:
            raise ValueError(
                f"Qwen4 {filename} mount differs from configs/profiles.json release {release}. "
                "Check the qualified service release and run registry.py --sync-client."
            )


def qualified_unit():
    return (
        checkout("QWEN4_ROOT", "qwen4-r9700") / "llm/qwen4/qwen4-radiance.service"
    ).read_text()


def generate():
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from qwen_r9700_lab import radiance_backend as backend

    folder = Path(__file__).parent / "configs"
    profiles = backend.read_backend_profiles(folder / "profiles.json")["backends"]
    policy = json.loads((folder / "models.json").read_text())
    contract = backend.build_contract(
        checkout("QWEN38_ROOT", "qwen3.8-r9700"),
        policy.pop("pins").__getitem__,
        profiles=profiles,
    )
    if profiles.get(policy["gpu"]["fleet"], {}).get("adapter") != backend.FLEET_ADAPTER:
        raise ValueError("Invalid native fleet adapter")
    if not re.fullmatch(r"/[a-zA-Z0-9_/-]+", policy["drive"]):
        raise ValueError("Invalid storage root")
    if "qwen4" in profiles:
        verify_qwen4_release(
            profiles["qwen4"],
            policy["drive"],
            qualified_unit(),
        )
    definitions = json.loads((folder / "model-catalog.json").read_text())
    workers = {}
    for name, row in profiles.items():
        legacy = row["adapter"] == backend.LEGACY_ADAPTER
        workers[name] = {
            "kind": "chat",
            "adapter": row["adapter"],
            "gpu_policy": "exclusive",
            "device": "gpu",
            "model": contract["model"] if legacy else row["model"],
            "port": contract["port"] if legacy else row["port"],
            "unit": policy["legacy_unit"] if legacy else row["unit"],
        }
    for name, spec in policy["workers"].items():
        if name in workers or not re.fullmatch("[a-z][a-z0-9-]*", name):
            raise ValueError("Invalid or duplicate worker name")
        definition = definitions[spec["model"]]
        spec.update(
            {k: definition[k] for k in ("weights", "budget_mib") if k in definition}
        )
        if spec["kind"] in {"clip", "face", "ocr", "text"}:
            cpu_only = spec.get("cpu_only", False)
            spec.update(
                device="cpu" if cpu_only else "auto",
                gpu_policy="cpu" if cpu_only else "opportunistic",
                adapter="python",
                gpu_unit=f"aimgr-worker-gpu@{name}.service",
                unit=f"aimgr-worker@{name}.service",
            )
            weights = Path(spec.pop("weights"))
            # Both OCR engines use the same workload directory. Only the
            # validated kind chooses the parent, never a configurable path.
            kind = spec["kind"]
            storage = Path("text") if kind == "text" else Path("images") / kind
            if (
                weights.is_absolute()
                or ".." in weights.parts
                or "storage" in spec
                or (not cpu_only and spec["budget_mib"] <= 0)
            ):
                raise ValueError("Invalid Python worker configuration")
            spec["model_dir"] = str(
                Path(policy["drive"]) / storage / "models" / weights
            )
        workers[name] = spec
    for name, limit in policy["gpu"].pop("shared_budget_mib").items():
        worker = workers.get(name)
        if (
            not worker
            or worker["device"] != "gpu"
            or worker["adapter"] == backend.LEGACY_ADAPTER
            or type(limit) is not int
            or limit <= 0
        ):
            raise ValueError(f"Invalid shared GPU budget for {name}")
        worker.update(gpu_policy="shared", budget_mib=limit)
    for row in workers.values():
        if row["device"] == "gpu":
            row.setdefault("gpu_policy", "exclusive")
        if row["adapter"] not in TYPES or not 0 < row["port"] <= 65535:
            raise ValueError("Unsupported worker adapter or port")
    policy["legacy"] = next(
        n for n, w in workers.items() if w["adapter"] == backend.LEGACY_ADAPTER
    )
    policy["audio"] = next(
        n for n, w in workers.items() if w["kind"] == "transcription"
    )
    if len({w["port"] for w in workers.values()}) != len(workers):
        raise ValueError("Duplicate worker port")
    policy["gpu"]["sysfs"] = str(chat_backend.GPU_USED.parent)
    # Chat model identities come from the qualified release contract.
    models = {
        w["model"]: {
            k: v for k, v in definitions.get(w["model"], {}).items() if k != "weights"
        }
        for w in workers.values()
    }
    for key, row in profiles.items():
        models[workers[key]["model"]].update(
            engine="Radiance",
            context_tokens=contract.get("max_model_len")
            if key == policy["legacy"]
            else row.get("contextWindow"),
        )
    return {
        **policy,
        "definitions": models,
        "profiles": profiles,
        "contract": contract,
        "workers": workers,
    }


def client_release(config):
    """Pin server artefacts independently of the client-selected fleet."""
    pins = dict(config["contract"])
    del pins["managed_services"], pins["legacy_label"]
    manifest = {"schema": "urn:aimgr:release:v1", "qwen38": pins}
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()


def sync_client(pi_source=None):
    """Refresh the compatibility files read by existing standalone clients."""
    folder = Path(__file__).parent / "configs"
    release = client_release(generate())
    client = pi_source or pi_root() / "integrations/pi/backend-lifecycle.json"
    launcher = (
        client.parents[2] / "launchers/radiance/scripts/pi-radiance-launch-helper"
    )
    source = launcher.read_text()
    pins = json.loads((folder / "models.json").read_text())["pins"]
    manifest = launcher.parents[1] / "client/aimgr-v1.json"
    if "readonly CLIENT_PINS_SHA256=" in source:
        if manifest.is_symlink() or manifest.parent.is_symlink():
            raise ValueError("Refusing to replace linked release manifest")
        pins["CLIENT_PINS_SHA256"] = hashlib.sha256(release).hexdigest()
    for key, value in pins.items():
        if not re.fullmatch("[A-Z_0-9]+", key) or not re.fullmatch(
            "[a-zA-Z0-9_./@-]+", value
        ):
            raise ValueError("Invalid release setting")
        source, count = re.subn(
            f"^readonly {key}=.*$",
            f"readonly {key}={value}",
            source,
            flags=re.MULTILINE,
        )
        if count != 1:
            raise ValueError(f"Expected a single {key} declaration")
    from deploy import replace

    if client.is_symlink():
        raise ValueError("Refusing to replace linked profile")
    if client.read_bytes() != (folder / "profiles.json").read_bytes():
        replace(client, (folder / "profiles.json").read_bytes())
    if "CLIENT_PINS_SHA256" in pins and (
        not manifest.exists() or manifest.read_bytes() != release
    ):
        replace(manifest, release)
    if source != launcher.read_text():
        launcher.write_text(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync-client", action="store_true")
    if parser.parse_args().sync_client:
        sync_client()
    else:
        print(json.dumps(generate(), indent=2))
