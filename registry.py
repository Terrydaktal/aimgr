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

# Deployment and client export read the sibling engine checkout. Running
# services use the bundled registry and never need a development checkout.
ROOT = Path(os.environ.get("INFERENCE_ROOT", Path(__file__).resolve().parent.parent / "inference")).resolve()
CONFIG = Path.home() / ".config/aimgr/registry.json"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def generate():
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from qwen_r9700_lab import radiance_backend as backend

    folder = Path(__file__).parent / "configs"
    profiles = backend.read_backend_profiles(folder / "profiles.json")["backends"]
    policy = json.loads((folder / "models.json").read_text())
    contract = backend.build_contract(
        ROOT, policy.pop("pins").__getitem__, profiles=profiles
    )
    shared = policy["gpu"]["share_with"]
    if profiles.get(shared, {}).get("adapter") != backend.FLEET_ADAPTER:
        raise ValueError("GPU sharing requires a configured fleet adapter")
    if not re.fullmatch(r"/[a-zA-Z0-9_/-]+", policy["drive"]):
        raise ValueError("Invalid storage root")
    if policy["shared"] not in {"shared", "containers/shared"}:
        raise ValueError("Invalid shared worker location")
    workers = {}
    for name, row in profiles.items():
        legacy = row["adapter"] == backend.LEGACY_ADAPTER
        workers[name] = {
            "kind": "chat",
            "adapter": row["adapter"],
            "gpu_policy": "shared" if name == shared else "exclusive",
            "device": "gpu",
            "model": contract["model"] if legacy else row["model"],
            "port": contract["port"] if legacy else row["port"],
            "unit": policy["legacy_unit"] if legacy else row["unit"],
        }
    for name, spec in policy["workers"].items():
        if name in workers or not re.fullmatch("[a-z][a-z0-9-]*", name):
            raise ValueError("Invalid or duplicate worker name")
        if spec["kind"] == "vision":
            cpu_only = spec.get("cpu_only", False)
            spec.update(
                device="cpu" if cpu_only else "auto",
                gpu_policy="cpu" if cpu_only else "opportunistic",
                adapter="vision",
                gpu_unit=f"aimgr-vision-gpu@{name}.service",
                unit=f"aimgr-vision@{name}.service",
            )
            weights = Path(spec.pop("weights"))
            storage = spec.pop("storage", name)
            if (
                weights.is_absolute()
                or ".." in weights.parts
                or not re.fullmatch("[a-z][a-z0-9-]*", storage)
                or (not cpu_only and spec["budget_mib"] <= 0)
            ):
                raise ValueError("Invalid vision configuration")
            spec["model_dir"] = str(Path(policy["drive"]) / storage / "models" / weights)
        workers[name] = spec
    for row in workers.values():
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
    return {**policy, "profiles": profiles, "contract": contract, "workers": workers}


def sync_client():
    """Refresh the compatibility files read by existing standalone clients."""
    folder = Path(__file__).parent / "configs"
    cfg = generate()
    launcher = ROOT / "scripts/pi-radiance-launch-helper"
    source = launcher.read_text()
    for key, value in json.loads((folder / "models.json").read_text())["pins"].items():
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
    client = ROOT / "integrations/pi/backend-lifecycle.json"
    if json.loads(client.read_text())["backends"] != cfg["profiles"]:
        client.write_bytes((folder / "profiles.json").read_bytes())
    if source != launcher.read_text():
        launcher.write_text(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync-client", action="store_true")
    if parser.parse_args().sync_client:
        sync_client()
    else:
        print(json.dumps(generate(), indent=2))
