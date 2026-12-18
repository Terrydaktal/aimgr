import hashlib
import json
import socket
import subprocess
import sys
from argparse import Namespace

import pytest

from qwen_r9700_lab import kv_cache as kv
from qwen_r9700_lab import kv_cache_opsec as opsec

PROJECT = "/workspace/money"
SID = "private-session-id"
NATIVE = "qwen4-35b-a3b-uncensored"


def relay(key):
    return hashlib.sha256(f"opsec-whonix-workstation-v1:{key}".encode()).hexdigest()


def record():
    return {
        "project": PROJECT,
        "qwen4": hashlib.sha256(SID.encode()).hexdigest(),
        "qwen3.8": "a" * 64,
        "generation": "b" * 64,
        "pending": False,
        "used": ["qwen3.8", "qwen4"],
        "last": "qwen4",
        "tokens": 105,
    }


def test_guest_reader_exports_only_metadata(tmp_path):
    project = tmp_path / "money"
    folder = project / ".pi/sessions"
    folder.mkdir(parents=True)
    history = [
        {"type": "session", "id": SID, "cwd": str(project)},
        {"type": "session_info", "name": "private-name"},
        {"type": "model_change", "modelId": kv.legacy.MODEL},
        {"type": "message", "message": {"role": "user", "content": "private-text"}},
        {"type": "compaction", "id": "boundary"},
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "model": NATIVE,
                "usage": {"input": 100, "output": 5},
            },
        },
    ]
    path = folder / "secret-file.jsonl"
    path.write_text("".join(json.dumps(entry) + "\n" for entry in history))
    (folder / "alias.jsonl").symlink_to(path)
    (folder / "bad.jsonl").write_text("corrupt")
    script = opsec.guest_script().replace(
        b"Path('/workspace')", f"Path({str(tmp_path)!r})".encode()
    )
    payload = subprocess.check_output([sys.executable, "-I", "-B", "-"], input=script)
    assert b"private-" not in payload and b"secret-file" not in payload
    expected = record()
    expected.update(project=str(project), generation=kv.legacy.js_digest("boundary"))
    expected["qwen3.8"] = kv.legacy.js_digest([str(path), SID])
    assert json.loads(payload) == [expected]


def test_guest_rows_merge_with_snapshot_and_live_request():
    item = record()
    local = opsec.summaries(json.dumps([item]))
    key = relay(item["qwen4"])
    disk = {"local": local, "qwen4": {"labels": {}}, "qwen3.8": {"chats": []}}
    (native,) = kv.chat_rows("qwen4", disk, {})
    (legacy,) = kv.chat_rows("qwen3.8", disk, {})
    assert native["origin"] == "opsec"
    assert native["title"] == legacy["title"] == "[opsec] /workspace/money"
    assert native["id"] == key and legacy["id"] == relay(item["qwen3.8"])
    assert native["reuse_status"] == "No snapshot"
    assert native["context_tokens"] == 105 and legacy.get("context_tokens") is None
    assert native.get("disk_cold_tokens") is None
    disk["qwen4"]["labels"][key] = 111
    sample = {
        "requests": [
            {
                "state": "decode",
                "session_id": "coherence-" + key,
                "prompt": 110,
                "disk_saved_tokens": 50,
            }
        ]
    }
    (merged,) = kv.chat_rows("qwen4", disk, sample)
    assert merged["title"] == native["title"] and merged["indexed"]
    assert merged["activity"] == "Generating"
    assert merged["disk_matched_tokens"] == 50
    disk["qwen3.8"]["chats"].append(
        {"id": legacy["id"], "generation": "c" * 64, "abi": "test"}
    )
    (old,) = kv.chat_rows("qwen3.8", disk, {})
    assert old["generation_behind"] and old["origin"] == "opsec"


def test_guest_metadata_cannot_claim_desktop_process_or_paths():
    invalid = [
        dict(record(), project=p)
        for p in (
            "/home/lewis",
            "/workspace/../x",
            "/workspace/x\x1b[31m",
            "/workspace2",
            "",
        )
    ]
    invalid.extend(
        [None, dict(record(), qwen4="not a hash"), dict(record(), tokens=True)]
    )
    valid = dict(record(), active_processes=[{"pid": 1}], title="injected", used=[])
    local = opsec.summaries(json.dumps([*invalid, valid]))
    assert len(local["qwen4"]) == 1
    summary = next(iter(local["qwen4"].values()))
    assert "active_processes" not in summary and "injected" not in summary["title"]
    assert not list(kv.chat_rows("qwen4", {"local": local}, {}))


def test_discovery_requires_existing_serial_master(tmp_path, monkeypatch):
    master = tmp_path / "master"
    monkeypatch.setattr(opsec, "MASTER", master)

    def run(command, **kwargs):
        assert master.is_socket()
        assert command[0] == "/usr/bin/ssh"
        assert command[command.index("-S") + 1] == str(master)
        assert "ProxyCommand=false" in command and kwargs["timeout"] <= 2
        return subprocess.CompletedProcess(command, 0, json.dumps([record()]).encode())

    monkeypatch.setattr(subprocess, "run", run)
    assert opsec.discover() == {}
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(master))
        assert relay(record()["qwen4"]) in opsec.discover()["qwen4"]


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"no_sessions": True},
        {"sessions_root": ["/custom"]},
        {"host": "local"},
        {"command": "audit"},
    ],
)
def test_desktop_defaults_only(monkeypatch, overrides):
    args = Namespace(
        host="ai",
        command="list",
        no_sessions=False,
        sessions_root=None,
        models=["qwen4"],
    )
    vars(args).update(overrides)
    monkeypatch.setattr(kv, "drive_probe", lambda _: {"available": False})
    monkeypatch.setattr(kv, "project_roots", list)
    monkeypatch.setattr(kv.legacy, "discover_sessions", lambda *a, **kw: ([], []))
    monkeypatch.setattr(
        kv,
        "local_metadata",
        lambda roots, data: data.update(local={"qwen4": {}, "qwen3.8": {}}),
    )
    monkeypatch.setattr(kv, "native_disk", lambda host: {"labels": {}})
    calls = []

    def discover():
        calls.append(True)
        return opsec.summaries(json.dumps([record()]))

    monkeypatch.setattr(opsec, "discover", discover)
    provisional = []
    disk = kv.collect_disk(args, progress=provisional.append)
    assert not provisional[0].get("local", {}).get("qwen4")
    assert bool(calls) == (not overrides)
    assert bool(list(kv.chat_rows("qwen4", disk, {}))) == (not overrides)
    if not overrides:

        def timeout():
            raise subprocess.TimeoutExpired("ssh", 2)

        monkeypatch.setattr(opsec, "discover", timeout)
        disk = kv.collect_disk(args)
        assert "qwen4" in disk and disk["errors"] == [
            "Opsec Pi session discovery unavailable"
        ]
