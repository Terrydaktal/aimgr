"""Read Pi metadata over the Opsec VM's existing serial SSH master only."""

import hashlib
import inspect
import json
import re
import subprocess
from pathlib import Path

from . import radiance_cache_cli as legacy

MASTER = Path("/run/opsec-whonix-terminal/master")
NAMESPACE = "opsec-whonix-workstation-v1"
DIGEST = re.compile("[a-f0-9]{64}")


def guest_inventory(workspace, read_session, legacy_model):
    """Runs in the guest. Never export transcript text, titles or raw session IDs."""
    import hashlib

    def worker(name):
        if name == legacy_model:
            return "qwen3.8"
        if name and name.startswith("qwen4-"):
            return "qwen4"

    for depth in range(4):
        for folder in workspace.glob("*/" * depth + ".pi/sessions"):
            if folder.resolve() != folder:
                continue
            project = str(folder.parent.parent)
            for path in folder.glob("*.jsonl"):
                try:
                    session = read_session(path, all_models=True)
                    if not session or session["cwd"] != project:
                        continue
                    used = {worker(name) for name in session["models"]} - {None}
                    yield {
                        "project": project,
                        "qwen4": hashlib.sha256(
                            session["session_id"].encode()
                        ).hexdigest(),
                        "qwen3.8": session["id"],
                        "generation": session["generation"],
                        "used": sorted(used) if session["has_messages"] else [],
                        "last": worker(session["last_turn_model"]),
                        "tokens": session["last_turn_tokens"],
                        "pending": session["pending_messages"] or session["partial"],
                    }
                except (OSError, ValueError, TypeError, OverflowError, RecursionError):
                    continue


def guest_script():
    # Reuse the desktop reader, including the checks for migrated Pi histories.
    return "\n".join(
        [
            "import contextlib, hashlib, json, os, stat, types",
            "from pathlib import Path",
            f"HISTORY_SCHEMA = {legacy.HISTORY_SCHEMA!r}",
            f"MODEL = {legacy.MODEL!r}",
            inspect.getsource(legacy.audit.open_regular),
            "audit = types.SimpleNamespace(open_regular=open_regular)",
            inspect.getsource(legacy.js_digest),
            inspect.getsource(legacy.session_identity_path),
            inspect.getsource(legacy.session_info),
            inspect.getsource(guest_inventory),
            "print(json.dumps(list(guest_inventory(Path('/workspace'), session_info, MODEL))))",
        ]
    ).encode()


def summaries(payload):
    # Namespace on the desktop, just like the relay. Never let a guest supply
    # a final backend ID, process ID, local file path or preview receipt.
    result = {"qwen4": {}, "qwen3.8": {}}
    if len(payload) > 2**20:
        raise ValueError("Oversized Opsec inventory")
    records = json.loads(payload)
    if not isinstance(records, list):
        raise TypeError("Invalid Opsec inventory")
    for item in records:
        if not isinstance(item, dict):
            continue
        project = item.get("project")
        tokens = item.get("tokens")
        used = item.get("used")
        if (
            not isinstance(project, str)
            or len(project) > 512
            or not project.isprintable()
            or not Path(project).is_relative_to("/workspace")
            or ".." in Path(project).parts
            or str(Path(project)) != project
            or not isinstance(used, list)
            or any(model not in ("qwen4", "qwen3.8") for model in used)
            or type(item.get("pending")) is not bool
            or (
                tokens is not None
                and (type(tokens) is not int or not 0 <= tokens <= 2**31)
            )
            or not all(
                isinstance(item.get(k), str) and DIGEST.fullmatch(item[k])
                for k in (*result, "generation")
            )
        ):
            continue
        for model, entries in result.items():
            key = hashlib.sha256(f"{NAMESPACE}:{item[model]}".encode()).hexdigest()
            entries[key] = {
                "origin": "opsec",
                "title": f"[opsec] {project}",
                "project": project,
                "used": model in used,
                "local_generation": item["generation"],
                "pending_messages": item["pending"],
                "last_turn_tokens": tokens if item.get("last") == model else None,
            }
    return result


def discover():
    if not MASTER.is_socket():
        return {}
    # opsec-vm run would start a stopped guest. Disable SSH fallback even
    # if the supervised master disappears between the socket check and exec.
    command = [
        "/usr/bin/ssh",
        "-T",
        "-F",
        "/dev/null",
        "-S",
        str(MASTER),
        "-o",
        "ControlMaster=no",
        "-o",
        "ProxyCommand=false",
        "-o",
        "BatchMode=yes",
        "-o",
        "ForwardAgent=no",
        "-o",
        "ForwardX11=no",
        "-o",
        "ClearAllForwardings=yes",
        "qwen@opsec-qwen",
        "/usr/bin/python3 -I -B -",
    ]
    proc = subprocess.run(
        command,
        input=guest_script(),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=2,
        check=True,
    )
    try:
        return summaries(proc.stdout)
    except (TypeError, RecursionError) as error:
        raise ValueError("Invalid Opsec inventory") from error
