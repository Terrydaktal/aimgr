"""Discover active workers and supply verified inputs to the snapshot codecs.

Runs locally or inside aimgr's self-contained, standard-library SSH payload.
"""

import http.client
import json
import subprocess
from pathlib import Path


def get(path):
    # Direct loopback only. Never follow redirects or inherit HTTP proxy settings.
    conn = http.client.HTTPConnection("127.0.0.1", 18000, timeout=3)
    try:
        conn.request("GET", path)
        reply = conn.getresponse()
        if reply.status != 200:
            raise ValueError(f"{path} returned HTTP {reply.status}")
        raw = reply.read(2**20 + 1)
        if len(raw) > 2**20:
            raise ValueError("Oversized aimgr response")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise TypeError("Invalid aimgr response")
        return data
    finally:
        conn.close()


def live_view(model):
    """Bind cleanup to an idle native worker and exclude its live session labels."""
    stats = get("/v1/chat/stats")
    if (
        stats.get("model") != model
        or stats.get("requests") != []
        or any(stats.get(field) != 0 for field in ("in_flight", "waiting", "running"))
    ):
        raise ValueError("Qwen4 is busy or the active model could not be confirmed")
    inventory = get("/v1/chat/sessions")
    revision = inventory.get("cache_revision")
    sessions = inventory.get("sessions")
    if (
        inventory.get("enabled") is not True
        or not isinstance(revision, str)
        or not revision
        or not isinstance(sessions, list)
        or not all(isinstance(row, dict) for row in sessions)
    ):
        raise ValueError("Cannot verify live Qwen4 sessions")
    return revision, {row.get("label") for row in sessions}


def _store_module():
    # The standalone manager release must not install a partial qwen_r9700_lab
    # namespace. The pinned 3.8 flush helper probes that package by import.
    if __name__ == "cache_deployment":
        from engines import kv_cache_store
    else:
        from qwen_r9700_lab import kv_cache_store
    return kv_cache_store


def deployment():
    store = _store_module()

    registry = Path.home() / ".config/aimgr/registry.json"
    worker = json.loads(registry.read_text())["workers"]["qwen4"]
    command = subprocess.run(
        [
            "systemctl",
            "--user",
            "show",
            "--property=ExecStart",
            "--value",
            "--",
            worker["unit"],
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    )
    model = worker["model"]
    try:
        identity = store.deployment_id(command.stdout, model)
    except (OSError, ValueError):
        identity = None
    return model, identity, store.snapshot_path(command.stdout, model)


def deployed_store():
    store = _store_module()

    model, identity, root = deployment()
    expected = store.QUALIFIED.get(identity)
    return {
        "model": model,
        "deployment_id": identity,
        **store.inspect_store(root, expected),
    }


def deployed_contract(root):
    from qwen_r9700_lab.radiance_cache_audit import ID, read_json

    try:
        registry, _ = read_json((Path.home() / ".config/aimgr/registry.json").resolve())
        contract = registry["contract"]
        if Path(contract["cache_root"]) == root and ID.fullmatch(contract["data_abi"]):
            return {
                "expected_abi": contract["data_abi"],
                "model": registry["workers"]["qwen38"]["model"],
            }
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return {}


def audit_metadata(root, storage):
    return {**deployed_contract(root), "drive": storage.drive_health(root)}


def legacy_revision(root):
    store = _store_module()

    registry = json.loads((Path.home() / ".config/aimgr/registry.json").read_text())
    return store.legacy_revision(
        root, registry["contract"], registry["workers"]["qwen38"]["model"]
    )


def revisions(models, legacy_root):
    store = _store_module()

    result = {}
    for model in models:
        try:
            result[model] = (
                store.native_revision(*deployment())
                if model == "qwen4"
                else legacy_revision(Path(legacy_root))
            )
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            subprocess.SubprocessError,
        ):
            # Unreadable stamps are a cache miss, never proof of a missing snapshot.
            continue
    return result


def main():
    try:
        import sys

        if len(sys.argv) == 4 and sys.argv[1] == "revisions":
            print(json.dumps(revisions(sys.argv[2].split(","), sys.argv[3])))
        else:
            print(json.dumps(deployed_store()))
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Qwen4 snapshot discovery failed: {error}") from error
