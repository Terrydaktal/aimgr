import hashlib
import json
import time
from argparse import Namespace

import pytest

from qwen_r9700_lab import kv_cache as kv
from qwen_r9700_lab import kv_cache_store as store

KEY = hashlib.sha256(b"test-id").hexdigest()
LABEL = "coherence-" + KEY


@pytest.fixture(autouse=True)
def no_remote_drive(monkeypatch):
    monkeypatch.setattr(kv, "drive_probe", lambda _: {"available": False})


def options(tmp_path):
    return Namespace(
        models=["qwen4"],
        host="ai",
        sessions_root=[tmp_path],
        no_sessions=False,
        telemetry=tmp_path,
        chat=None,
    )


def manager(state):
    return {
        "schema": "urn:aimgr:telemetry:v1",
        "worker_status": {k: {"state": state} for k in ("qwen4", "qwen38")},
        "inference": {"kv_tokens_used": 124, "kv_tokens_max": 10000},
    }


def test_pinned_mount_instead_of_build_or_directory_age(tmp_path):
    cmd = f"podman run -v /build/new:/bin/app -v {tmp_path}/older:/snapshots:rw image"
    assert store.snapshot_path(cmd, "model") == tmp_path / "older/model"
    for bad in ("", cmd + " -v /other:/snapshots"):
        with pytest.raises(ValueError):
            store.snapshot_path(bad, "model")
    with pytest.raises(ValueError):
        store.snapshot_path(cmd, "../escape")


def test_disk_only_labels_join_header_without_reading_transcript(tmp_path, monkeypatch):
    (tmp_path / LABEL).write_text("123 999999")
    (tmp_path / "coherence-unrelated").touch()
    pool = tmp_path / "blocks.bin"
    pool.write_bytes(b"one block")
    (tmp_path / "chat.jsonl").write_bytes(
        b'{"type":"session","id":"test-id","cwd":"/project"}\ninvalid transcript\xff'
    )
    args = options(tmp_path)
    monkeypatch.setattr(kv, "native_disk", lambda host: store.inspect_store(tmp_path))

    def offline(path):
        assert path == "/v1/manager/telemetry?detail=workers"
        return manager("offline")

    monkeypatch.setattr(kv, "get", offline)
    disk = kv.collect_disk(args)
    data = kv.report(args, disk, kv.collect_live(args))
    assert not data["errors"]
    worker = data["workers"]["qwen4"]
    assert worker["allocated_bytes"] == pool.stat().st_blocks * 512
    assert len(worker["chats"]) == 1
    row = worker["chats"][0]
    assert row["project"] == "/project" and row["state"] == "indexed"
    assert row.get("disk_tokens") is None and row.get("resume_tokens") is None
    assert "invalid transcript" not in json.dumps(data)


def test_refuses_symlink(tmp_path):
    (tmp_path / LABEL).symlink_to("blocks.bin")
    with pytest.raises(ValueError):
        store.inspect_store(tmp_path)


def test_native_sessions_preserve_overlapping_counts_and_branches(
    tmp_path, monkeypatch
):
    args = options(tmp_path)
    args.chat = "PRoject"
    disk = {
        "qwen4": {"labels": {KEY: 1}, "allocated_bytes": 400},
        "projects": {KEY: "/project"},
    }
    responses = {
        "/v1/manager/telemetry?detail=workers": manager("idle"),
        "/v1/chat/sessions": {
            "sessions": [
                {
                    "id": 1,
                    "label": LABEL,
                    "on_host": 4,
                    "disk_tokens": 99,
                    "resume_tokens": 101,
                },
                {
                    "id": 2,
                    "label": LABEL,
                    "on_device": 2,
                    "disk_tokens": 80,
                    "resume_tokens": 80,
                },
                {"label": "unrelated", "resume_tokens": 999},
            ]
        },
    }
    monkeypatch.setattr(kv, "get", responses.__getitem__)
    data = kv.report(args, disk, kv.collect_live(args))
    worker = data["workers"]["qwen4"]
    assert worker["pool"]["kv_tokens_used"] == 124
    assert worker["allocated_bytes"] == 400
    assert [
        (r["memory"], r["disk_tokens"], r["resume_tokens"]) for r in worker["chats"]
    ] == [("RAM", 99, 101), ("VRAM", 80, 80)]
    assert "1 chat" in kv.lines(data)[0][1]
    details = kv.lines(data, details=True)[0]
    assert "  Memory · VRAM" in details
    assert "  Resume · 101 tokens" in details
    assert "  Blocks · - GPU 4 RAM" in details


def test_unreachable_is_distinct_from_unloaded(monkeypatch, capsys):
    def disconnected(path):
        raise ConnectionRefusedError("unavailable")

    monkeypatch.setattr(kv, "get", disconnected)
    monkeypatch.setattr(kv, "native_disk", lambda host: {"labels": {KEY: 1}})
    assert kv.main(["--model", "qwen4", "--json", "--no-sessions"]) == 2
    data = json.loads(capsys.readouterr().out)
    assert data["errors"] and data["workers"]["qwen4"]["state"] == "unknown"
    assert data["workers"]["qwen4"]["chats"][0]["id"] == KEY


def test_legacy_residency_requires_fresh_matching_generation(tmp_path, monkeypatch):
    args = options(tmp_path)
    args.models = ["qwen3.8"]
    monkeypatch.setattr(kv, "get", lambda path: manager("idle"))
    cache = {
        "abi": "a",
        "live": True,
        "observed_at_ms": 1,
        "chats": [{"chat_id": KEY, "generation": "b", "ram_tokens": 10}],
    }
    monkeypatch.setattr(kv.live, "read_sample", lambda path: {"cache": cache})
    assert "coverage" not in kv.collect_live(args)
    cache["observed_at_ms"] = int(time.time() * 1000)
    sample = kv.collect_live(args)
    disk = {"chats": [{"abi": "a", "id": KEY, "generation": "older"}]}
    rows = list(kv.legacy_rows(disk, sample))
    assert not rows[0]["memory"] and rows[1]["memory"] == "RAM"
    disk["chats"][0]["generation"] = "b"
    rows = list(kv.legacy_rows(disk, sample))
    assert len(rows) == 1 and rows[0]["memory"] == "RAM"


def test_vllm_keeps_helper_arguments(monkeypatch):
    monkeypatch.setattr(kv.legacy, "main", lambda argv: argv)
    assert kv.main(["vllm", "audit", "--json"]) == ["audit", "--json"]


def test_watch_does_not_rescan_disk_on_every_frame(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        kv, "native_disk", lambda host: calls.append(host) or {"labels": {KEY: 1}}
    )
    monkeypatch.setattr(kv, "get", lambda path: manager("offline"))
    monkeypatch.setattr(time, "sleep", lambda *_: None)
    assert (
        kv.main(
            ["--model", "qwen4", "--no-sessions", "watch", "--json", "--count", "2"]
        )
        == 0
    )
    assert calls == ["ai"]
    assert len(capsys.readouterr().out.splitlines()) == 2


def test_native_audit_checks_ordered_fingerprint_and_missing_pool_files(tmp_path):
    for name in store.POOL_FILES:
        (tmp_path / name).write_bytes(b"x")
    tier = tmp_path / "tier.json"
    fields = {"z": "x", "a": "b"}
    digest = hashlib.sha256(b"format=RKVJ1\nz=x\na=b\n").hexdigest()
    tier.write_text(json.dumps({"format": "RKVJ1", "sha256": digest, "fields": fields}))
    assert not store.inspect_store(tmp_path)["issues"]
    tier.write_text(
        json.dumps({"format": "RKVJ1", "sha256": digest, "fields": {"z": "changed"}})
    )
    (tmp_path / "journal.bin").unlink()
    assert set(store.inspect_store(tmp_path)["issues"]) == {
        "Missing journal.bin",
        "Invalid tier.json fingerprint",
    }


@pytest.mark.parametrize(
    "args,code",
    [
        ([], 1),
        (["--model", "qwen4"], 0),
        (["--model", "qwen38"], 1),
        (["--model", "qwen3.8"], 1),
        (["--chat", "no-such-id"], 1),
    ],
)
def test_audit_is_storage_only_and_respects_scope(args, code, monkeypatch, capsys):
    def legacy_disk(host, *, audit):
        assert audit
        return {
            "allocated_bytes": 500,
            "chats": [
                {
                    "id": KEY,
                    "abi": "x",
                    "generation": "initial",
                    "issues": ["INCOMPLETE_PUBLICATION"],
                }
            ],
        }

    monkeypatch.setattr(
        kv, "native_disk", lambda host: {"allocated_bytes": 1000, "labels": {KEY: 1}}
    )
    monkeypatch.setattr(kv, "legacy_disk", legacy_disk)
    monkeypatch.setattr(
        kv, "collect_live", lambda *_: pytest.fail("network telemetry during audit")
    )
    assert kv.main(["audit", "--no-sessions", "--json", *args]) == code
    data = json.loads(capsys.readouterr().out)
    if not args:
        assert data["workers"]["qwen4"]["findings"] == []
        assert data["workers"]["qwen3.8"]["findings"] == [
            KEY[:12] + "  INCOMPLETE_PUBLICATION"
        ]


def test_audit_storage_error_has_separate_exit_code(monkeypatch, capsys):
    def fail(_):
        raise OSError("storage missing")

    monkeypatch.setattr(kv, "native_disk", fail)
    assert kv.main(["audit", "--no-sessions", "--model", "qwen4"]) == 2
    assert "storage missing" in capsys.readouterr().out


def test_combined_dashboard_restores_live_and_storage_columns(tmp_path):
    args = options(tmp_path)
    args.models = ["qwen3.8"]
    disk = {
        "qwen3.8": {
            "allocated_bytes": 4096,
            "traffic": {"written_file_bytes": 2048, "deleted_written_file_bytes": 512},
            "chats": [
                {
                    "id": KEY,
                    "abi": "a" * 64,
                    "generation": "one",
                    "state": "ready",
                    "valid_blocks": 4,
                    "expected_blocks": 4,
                    "coverage_percent": 100,
                    "published_tokens": 75,
                    "disk_bytes": 1024,
                    "written_bytes": 2048,
                    "read_bytes": 512,
                    "handover": {"data_bytes": 4096},
                    "tail": {"bytes": 512},
                }
            ],
        },
        "local": {
            "qwen3.8": {
                KEY: {
                    "title": "Office",
                    "used": True,
                    "local_generation": "one",
                    "last_turn_tokens": 110,
                    "active_processes": [{"pid": 1234, "port": 18000}],
                }
            }
        },
    }
    sample = {
        "phases": {
            (KEY, "one"): {
                "phase": "prefill",
                "input_tokens": 110,
                "computed_tokens": 80,
                "cached_tokens": 50,
            }
        },
        "coverage": {
            "live": True,
            "complete": True,
            "abi": "a" * 64,
            "chats": [
                {
                    "chat_id": KEY,
                    "generation": "one",
                    "gpu_tokens": 20,
                    "ram_tokens": 50,
                    "disk_tokens": 80,
                    "disk_saved_tokens": 75,
                    "input_tokens": 110,
                }
            ],
        },
        "hardware": {
            "junction_millicelsius": 35000,
            "edge_millicelsius": 29000,
            "fan_percent": 25,
        },
    }
    data = kv.report(args, disk, sample)
    row = data["workers"]["qwen3.8"]["chats"][0]
    assert [
        row[k]
        for k in (
            "gpu_tokens",
            "ram_tokens",
            "disk_tokens",
            "cold_tokens",
            "context_tokens",
        )
    ] == [20, 30, 75, 30, 110]
    row.update(shared_bytes=256, exclusive_bytes=768)
    lines, header = kv.lines(data)
    assert " ".join(lines[header - 1].split()).endswith(
        "Disk bytes Exclusive Reads Writes"
    )
    assert "Shared" not in lines[header - 1]
    assert " ".join(lines[header].split()).endswith("1.0 KiB 768 B 512.0 B 2.0 KiB")
    for key in (
        "CHAT",
        "Activity",
        "Disk status",
        "GPU tok",
        "RAM tok",
        "Disk tok",
        "Cold tok",
        "Context tok",
        "Disk bytes",
        "Reads",
        "Writes",
    ):
        assert key in lines[header - 1]
    for cell in (
        "Office",
        "qwen3.8-27b",
        "1.0 KiB",
        "2.0 KiB",
        "Unverified",
    ):
        assert cell in lines[header]
    details = kv.lines(data, details=True)[0]
    assert lines[header - 1].endswith("Writes")
    assert lines[header].endswith("2.0 KiB")
    assert any("Storage · Partial" in line for line in details)
    assert "  Published / last turn · 75 / 110" in details
    assert "  Blocks · 4/4 100%" in details
    assert "  Handover RAM · 4.0 KiB" in details
    assert "  Tail RAM · 512.0 B" in details
    assert "  Cache coverage · PARTLY CACHED" in details
    assert "  Checkpoint pending" in details
    for removed in (
        "STATE",
        "PARTLY CACHED",
        "CHECKPOINT PENDING",
        "ID / ABI",
        "PID/PORT",
        "Project",
        "1234/18000",
    ):
        assert removed not in lines[header - 1] + lines[header]
    assert "35°C" in lines[0] and "snapshot traffic" in lines[2]
    assert kv.live.scroll_columns(lines[header], lines[header - 1], 80, 100).startswith(
        "Office"
    )
    assert kv.live.scroll_columns(
        lines[header - 1], lines[header - 1], 80, 100
    ).startswith("CHAT")


def test_native_requests_provide_tokens_not_block_counts(tmp_path):
    args = options(tmp_path)
    sample = {
        "sessions": [
            {
                "label": LABEL,
                "on_host": 3,
                "on_device": 1,
                "tokens": 80,
                "disk_tokens": 55,
            }
        ]
    }
    row = kv.report(args, {}, sample)["workers"]["qwen4"]["chats"][0]
    assert row["context_tokens"] == 80 and row.get("gpu_tokens") is None
    sample["requests"] = [
        {
            "state": "prefill",
            "session_id": LABEL,
            "vram_tokens": 12,
            "ram_tokens": 20,
            "prompt": 120,
            "cached": 55,
            "computed": 90,
            "disk_saved_tokens": 32,
        }
    ]
    row = kv.report(args, {}, sample)["workers"]["qwen4"]["chats"][0]
    assert (row["gpu_tokens"], row["ram_tokens"], row["cold_tokens"]) == (12, 20, 30)
    assert row["matched_tokens"] == 55 and row["disk_tokens"] == 32
    assert row["context_tokens"] == 120 and row["phase"] == "prefill"
    assert row.get("disk_bytes") is None


def test_local_chat_without_snapshot_title_and_pid_survive_model_switch(
    tmp_path, monkeypatch
):
    args = options(tmp_path)
    args.models = ["qwen4", "qwen3.8"]
    session = tmp_path / "session.jsonl"
    items = [
        {"type": "session", "id": "test-id", "cwd": "/desk"},
        {"type": "session_info", "name": "Example"},
        {"type": "model_change", "modelId": kv.legacy.MODEL},
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "model": "qwen4-35b-a3b-uncensored",
                "content": "private text",
                "usage": {"input": 9, "output": 3, "cacheRead": 20},
            },
        },
    ]
    session.write_text("".join(json.dumps(item) + "\n" for item in items))
    old_id = kv.legacy.js_digest([str(session), "test-id"])
    marker = {"chat_id": old_id, "pid": 123, "port": 18000}
    monkeypatch.setattr(
        kv.legacy, "discover_active_processes", lambda *_: ([marker], [])
    )
    disk = {"qwen4": {}, "qwen3.8": {}, "errors": []}
    kv.local_metadata([tmp_path], disk)
    data = kv.report(args, disk, {})
    new = data["workers"]["qwen4"]["chats"][0]
    old = data["workers"]["qwen3.8"]["chats"][0]
    assert (
        new["id"] == KEY and new["state"] == "no snapshot" and new["title"] == "Example"
    )
    assert new["active_processes"] == [marker] and new["last_turn_tokens"] == 32
    assert old["id"] == old_id and not old["active_processes"]
    assert old.get("last_turn_tokens") is None
    assert "private text" not in json.dumps(data)
    with session.open("a") as stream:
        stream.write(json.dumps({"type": "compaction", "id": "compact1"}) + "\n")
    kv.local_metadata([tmp_path], disk)
    assert (
        kv.report(args, disk, {})["workers"]["qwen4"]["chats"][0]["context_tokens"]
        is None
    )


def test_dashboard_sorts_chat_names_across_models(tmp_path):
    args = options(tmp_path)
    args.models.append("qwen3.8")
    disk = {
        "qwen4": {"labels": {KEY: 0}, "model": "qwen4-35b-a3b-uncensored"},
        "projects": {KEY: "beta"},
        "qwen3.8": {
            "chats": [
                {
                    "id": title,
                    "title": title,
                    "abi": "x",
                    "generation": "g",
                    "state": "ready",
                }
                for title in ["Zulu", "Alpha"]
            ]
        },
    }
    data = kv.report(args, disk, {})
    lines, header = kv.lines(data)
    assert [line.split()[0] for line in lines[header:]] == ["Alpha", "beta", "Zulu"]
    start, end = (lines[header - 1].index(col) for col in ("MODEL", "Activity"))
    assert [line[start:end].strip() for line in lines[header:]] == [
        "qwen3.8-27b",
        "qwen4-35b-a3b",
        "qwen3.8-27b",
    ]
    assert data["workers"]["qwen4"]["model"] == "qwen4-35b-a3b-uncensored"
    assert data["workers"]["qwen3.8"]["chats"][0]["title"] == "Alpha"


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({}, "Compatible"),
        ({"generation_behind": True}, "Outdated"),
        ({"generation_behind": True, "state": "incomplete"}, "Incomplete"),
        ({"abi": "old"}, "Incompatible"),
        ({"pending_messages": True}, "Partial"),
        ({"state": "busy"}, "Unknown"),
        ({"state": "no snapshot"}, "No snapshot"),
    ],
)
def test_snapshot_status_uses_deployed_abi_and_generation(fields, expected):
    row = {"state": "ready", "abi": "new", **fields}
    assert kv.disk_status("qwen3.8", {"expected_abi": "new"}, row, {})[0] == expected


def test_native_label_requires_surviving_pair(tmp_path, monkeypatch):
    import struct

    def seal(record):
        crc = 0xFFFFFFFF
        for byte in record[:-4]:
            crc ^= byte
            for _ in range(8):
                crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
        return record[:-4] + struct.pack("<I", crc ^ 0xFFFFFFFF)

    def record(kind, store_id, hi=1, epoch=1, slot=0, parent=0):
        data = bytearray(128)
        struct.pack_into(
            "<4sBBHi4xQ8xQQQQq",
            data,
            0,
            b"RKJR",
            kind,
            store_id,
            4 if store_id == 0 else 0,
            slot,
            epoch,
            hi,
            2,
            parent,
            2 if parent else 0,
            4 if store_id else slot,
        )
        return seal(data)

    fields = {"entry": "block=4 payload=20", "snapshot": "payload=20 interval=2"}
    fingerprint = "ab" * 32
    tier = {"sha256": fingerprint, "fields": fields}
    (tmp_path / LABEL).write_text("1 2\n")
    journal = tmp_path / "journal.bin"
    for kind, name in enumerate(("blocks.bin", "ckpts.bin")):
        header = bytearray(256)
        struct.pack_into(
            "<4sHBxQ16sQQ16xq",
            header,
            0,
            b"RKVS",
            1,
            kind,
            20,
            bytes.fromhex(fingerprint)[:16],
            1,
            2,
            4 if kind else 0,
        )
        (tmp_path / name).write_bytes(bytes(4096 - 256) + seal(header) + bytes(4096))

    def status(expected=fingerprint):
        return store.check_labels(tmp_path, {KEY: 0}, tier, expected)[KEY][0]

    both = record(1, 0) + record(1, 1)
    journal.write_bytes(both + record(3, 0))
    assert status() == "Compatible"
    assert store.check_labels(tmp_path, {KEY: 0}, tier, fingerprint)[KEY][2] == 4
    (tmp_path / LABEL).write_text("3 2\n")
    journal.write_bytes(both + record(1, 0, hi=3, slot=1, parent=1))
    partial = store.check_labels(tmp_path, {KEY: 0}, tier, fingerprint)[KEY]
    assert (partial[0], partial[2]) == ("Partial", 4)
    # One child and two references to its parent share one checkpoint.
    (tmp_path / LABEL).write_text("3 2\n1 2\n1 2\n")
    (tmp_path / "LOCK").touch()
    (tmp_path / "tier.json").write_text("{}")
    monkeypatch.setattr(store, "read_tier", lambda _: tier)
    info = store.inspect_store(tmp_path, fingerprint)
    assert info["label_usage"][KEY] == {
        "blocks": 2,
        "block_bytes": 8192,
        "checkpoints": 1,
        "checkpoint_bytes": 4096,
        "label_bytes": 12,
    }
    row = next(kv.chat_rows("qwen4", {"qwen4": info}, {}))
    assert row["disk_bytes"] == 12288 + 12
    assert row["disk_status"] == "Partial"
    (tmp_path / LABEL).write_text("3 2\n")
    journal.write_bytes(both + record(1, 0, hi=3, slot=1, parent=9))
    assert status() == "Incomplete"
    assert (
        store.inspect_store(tmp_path, fingerprint)["label_usage"][KEY]["block_bytes"]
        == 4096
    )
    journal.write_bytes(both)
    (tmp_path / LABEL).write_text("1 2\n")
    assert status(None) == "Unknown"
    assert status("aa" * 32) == "Incompatible"
    (tmp_path / LABEL).write_text("3 4\n1 2\n")
    assert status() == "Partial"
    for event, counts in [
        (record(2, 0), (0, 1)),
        (record(4, 255), (0, 0)),
        (record(1, 1, hi=4, epoch=2), (1, 0)),
    ]:
        journal.write_bytes(both + event)
        assert status() == "Incomplete"
        info = store.inspect_store(tmp_path, fingerprint)
        usage = info["label_usage"][KEY]
        assert (usage["blocks"], usage["checkpoints"]) == counts
        row = next(kv.chat_rows("qwen4", {"qwen4": info}, {}))
        assert row["disk_bytes"] == 4096 * sum(counts) + 8
    journal.write_bytes(both + b"torn")
    assert status() == "Unknown"
    journal.write_bytes(both)
    (tmp_path / "blocks.bin").write_bytes(bytes(4096))
    assert status() == "Incomplete"


def test_preview_matches_session_model_and_worker():
    disk = {
        "qwen4": {"labels": {KEY: 1}, "model": "qwen4-test"},
        "local": {
            "qwen4": {
                KEY: {
                    "session_hash": KEY,
                    "active_processes": [{"pid": 42}],
                    "local_generation": 0,
                }
            }
        },
    }
    preview = {
        "model": "qwen4-test",
        "session": KEY,
        "total": 100,
        "matched": 80,
        "disk": 60,
    }

    def read(state="idle", **overrides):
        sample = {
            "cache_revision": "current",
            "states": {"qwen4": state},
            "previews": {42: {**preview, "revision": "current", **overrides}},
        }
        return next(kv.chat_rows("qwen4", disk, sample))

    row = read()
    assert (row["cold_tokens"], row["disk_tokens"]) == (20, 60)
    assert read(matched=0)["cold_tokens"] == 100
    assert read(matched=0)["disk_tokens"] == 0
    disk["qwen4"]["label_usage"] = {
        KEY: {
            "blocks": 1,
            "block_bytes": 4096,
            "checkpoints": 0,
            "checkpoint_bytes": 0,
            "label_bytes": 164,
        }
    }
    assert read(matched=0, disk=0)["disk_bytes"] == 4260
    assert read("offline")["disk_bytes"] == 4260
    assert read(context=86)["cold_tokens"] == 6
    assert read(context=79)["cold_tokens"] == 0
    assert read(context=110)["cold_tokens"] == 20
    assert read(disk=81)["disk_tokens"] is None
    for invalid in (
        read("offline"),
        read(revision="stale"),
        read(session="other"),
        read(model="other"),
        read(matched=101),
    ):
        assert "cold_tokens" not in invalid


def test_verify_offline_and_ambiguous(capsys, monkeypatch):
    monkeypatch.setattr(
        kv,
        "collect_disk",
        lambda args: {"qwen4": {"labels": {KEY: 1, KEY[:8] + "a" * 56: 2}}},
    )
    monkeypatch.setattr(
        kv, "collect_live", lambda args: {"states": {"qwen4": "offline"}}
    )
    assert kv.main(["verify", KEY[:8], "--model", "qwen4"]) == 2
    assert "Ambiguous" in capsys.readouterr().out
    assert kv.main(["verify", KEY, "--model", "qwen4"]) == 0
    assert "Prompt reuse unconfirmed · worker offline" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("phase", "expected"),
    [
        ("prefill", "Prefilling"),
        ("decode", "Generating"),
        ("restoring", "Restoring"),
        ("waiting", "Queued"),
        ("preempted", "Paused"),
    ],
)
def test_native_activity_independent_of_storage(phase, expected):
    disk = {"qwen4": {"labels": {KEY: 0}, "checks": {KEY: ("Incomplete", "missing")}}}
    sample = {"requests": [{"session_id": LABEL, "state": phase}]}
    (row,) = kv.chat_rows("qwen4", disk, sample)
    assert (row["activity"], row["disk_status"]) == (expected, "Incomplete")


@pytest.mark.parametrize(
    ("phase", "expected"),
    [
        ("gpu_queue", "Queued"),
        ("priority_wait", "Queued"),
        ("admission", "Preparing"),
        ("cache_restore", "Restoring"),
        ("generate", "Generating"),
        ("prefill", "Prefilling"),
    ],
)
def test_legacy_activity_before_cache_publication(phase, expected):
    sample = {"phases": {(KEY, "one"): {"phase": phase}}}
    (row,) = kv.chat_rows("qwen3.8", {"qwen3.8": {"expected_abi": "a"}}, sample)
    assert row["activity"] == expected
    assert row["disk_status"] == "No snapshot"


def test_offline_worker_has_idle_chats_and_unreachable_worker_has_unknown_activity():
    disk = {"qwen4": {"labels": {KEY: 0}}}
    for state, expected in [
        ("offline", "Idle"),
        ("idle", "Idle"),
        ("unreachable", "Unknown"),
    ]:
        (row,) = kv.chat_rows("qwen4", disk, {"states": {"qwen4": state}})
        assert row["activity"] == expected


@pytest.mark.parametrize(
    ("state", "computed", "cold"),
    [
        ("prefill", 80, 20),
        ("prefill", None, None),
        ("prefill", 101, None),
        ("prefill", 42, None),
        ("decode", 120, 0),
        ("restoring", 10, None),
        ("waiting", 0, None),
    ],
)
def test_active_tokens_use_prefill_progress_and_do_not_inherit_old_disk(
    state, computed, cold
):
    sample = {
        "sessions": [{"label": LABEL, "disk_tokens": 90}],
        "requests": [
            {
                "session_id": LABEL,
                "state": state,
                "prompt": 100,
                "computed": computed,
                "cached": 50,
                "disk_saved_tokens": 101,
            }
        ],
    }
    (row,) = kv.chat_rows("qwen4", {}, sample)
    assert row.get("cold_tokens") == cold
    assert row["disk_tokens"] is None


def test_disk_inventory_counts_are_not_prompt_matches():
    disk = {
        "qwen4": {"labels": {KEY: 1}, "saved_tokens": {KEY: 2048}},
        "local": {"qwen4": {KEY: {"local_generation": 0, "last_turn_tokens": 42000}}},
    }
    (row,) = kv.chat_rows("qwen4", disk, {"states": {"qwen4": "offline"}})
    assert row["disk_tokens"] == 2048 and row.get("cold_tokens") is None
    sample = {
        "coverage": {
            "live": True,
            "complete": True,
            "abi": "a",
            "chats": [
                {
                    "chat_id": KEY,
                    "generation": "g",
                    "input_tokens": 110,
                    "disk_tokens": 80,
                    "disk_saved_tokens": 75,
                    "gpu_tokens": 20,
                    "ram_tokens": 50,
                }
            ],
        }
    }
    (row,) = kv.chat_rows("qwen3.8", {}, sample)
    assert row["disk_tokens"] == 75 and row.get("cold_tokens") is None


@pytest.fixture(autouse=True)
def private_index(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return kv.index.directory()


def test_incremental_index_rechecks_guard_and_does_not_trust_corruption(
    private_index, tmp_path, monkeypatch
):
    args = options(tmp_path)
    args.command = "list"
    args.inventory_interval = 30
    calls = []
    guard = {"qwen4": {"revision": "A", "labels": {KEY: 1}}}
    monkeypatch.setattr(kv, "revisions", lambda *_: guard)
    monkeypatch.setattr(kv, "local_metadata", lambda *_: None)

    def scan(host):
        calls.append(host)
        return {
            "labels": {KEY: 1},
            "checks": {KEY: ("Compatible", "matched")},
            "label_usage": {},
        }

    monkeypatch.setattr(kv, "native_disk", scan)
    # A pre-accounting inventory must be upgraded without dropping stored previews.
    kv.index.remember("ai", "qwen4", "A", {"labels": {KEY: 1}})
    assert kv.index.cached("ai", "qwen4", "A") is None
    partial = []
    kv.collect_disk(args, progress=partial.append)
    assert next(kv.chat_rows("qwen4", partial[0], {}))["reuse_status"] == "Checking"
    assert kv.collect_disk(args)["qwen4"]["index_hit"]
    assert len(calls) == 1
    path = private_index / "ai-qwen4.json"
    assert path.stat().st_mode & 0o777 == 0o600
    path.write_text('{"broken":')
    kv.collect_disk(args)
    guard["qwen4"]["revision"] = "B"
    kv.collect_disk(args)
    assert len(calls) == 3
    args.command = "audit"
    args.no_sessions = True
    kv.collect_disk(args)
    assert len(calls) == 4


def test_index_never_reuses_scan_during_publication(
    private_index, tmp_path, monkeypatch
):
    args = options(tmp_path)
    args.command = "list"
    args.inventory_interval = 30
    sequence = iter(("old", "new"))
    monkeypatch.setattr(
        kv, "revisions", lambda *_: {"qwen4": {"revision": next(sequence)}}
    )
    monkeypatch.setattr(kv, "native_disk", lambda _: {"labels": {KEY: 1}})
    disk = kv.collect_disk(args)
    assert disk["qwen4"]["changed"]
    assert not (private_index / "ai-qwen4.json").exists()
    assert next(kv.chat_rows("qwen4", disk, {}))["reuse_status"] == "Unverified"


def test_saved_session_summary_contains_no_messages(private_index, tmp_path):
    path = tmp_path / "chat.jsonl"
    path.write_text(
        '{"type":"session","id":"abc","cwd":"/tmp"}\n'
        '{"type":"message","message":{"role":"user","content":"sensitive text"}}\n'
    )
    reader, updates, _ = kv.index.sessions(kv.local_session)
    reader(path)
    kv.index.write("sessions", updates)
    assert "sensitive text" not in (private_index / "sessions.json").read_text()
    reader, _, _ = kv.index.sessions(
        lambda _: pytest.fail("Unexpected transcript parse")
    )
    assert reader(path)["pending_messages"]
    previous = kv.index.session_stamp(path)
    path.write_text(path.read_text().replace("sensitive", "different"))
    assert kv.index.session_stamp(path) != previous


def test_only_verified_disk_overlap_is_subtracted(private_index):
    session = {
        "session_hash": KEY,
        "active_processes": [{"pid": 42}],
        "local_generation": "first",
        "session_stamp": "s",
        "project_stamp": "p",
        "client_stamp": "client",
        "transcript": "T",
        "current_build": True,
    }
    info = {
        "labels": {KEY: 1},
        "model": "qwen4-test",
        "store_revision": "rev",
        "saved_tokens": {KEY: 100},
    }
    disk = {"qwen4": info, "local": {"qwen4": {KEY: session}}}
    preview = {
        "model": "qwen4-test",
        "session": KEY,
        "total": 101,
        "context": 100,
        "matched": 100,
        "disk": 60,
        "transcript": "T",
        "revision": "r",
        "projection": dict.fromkeys(
            ("branch", "request", "tools", "instructions"), KEY
        ),
    }
    live = {
        "cache_revision": "r",
        "states": {"qwen4": "ready"},
        "previews": {42: preview},
    }

    def row(sample):
        return next(kv.chat_rows("qwen4", disk, sample))

    assert row(live)["cold_tokens"] == 0
    assert row(live)["disk_cold_tokens"] == 40
    assert row(live)["reuse_status"] == "Partial"
    assert "disk_cold_tokens" not in row({**live, "cache_revision": None})
    session["active_processes"] = []
    session["proof"] = kv.index.read("match-" + store.digest(["qwen4", KEY]))
    assert row({})["disk_matched_tokens"] == 60
    for field in ("project_stamp", "session_stamp", "client_stamp", "local_generation"):
        old = session[field]
        session[field] = "different"
        assert "disk_cold_tokens" not in row({})
        session[field] = old
    key = hashlib.sha256(("qwen4-test:" + KEY).encode()).hexdigest()
    receipt = private_index / ("preview-" + key + ".json")
    receipt.write_text(json.dumps(preview))
    receipt.chmod(0o600)
    assert row({})["disk_matched_tokens"] == 60
    receipt.write_text(json.dumps({**preview, "disk": 59}))
    assert "disk_matched_tokens" not in row({})
    preview["projection"]["tools"] = "e" * 64
    receipt.write_text(json.dumps(preview))
    assert row({})["reuse_status"] == "Unverified"
    receipt.unlink()
    info["store_revision"] = "evicted"
    assert "disk_matched_tokens" not in row({})


@pytest.mark.parametrize(
    ("durable", "expected"),
    [(0, "Invalidated"), (50, "Partial"), (100, "Reusable"), (None, "Unverified")],
)
def test_legacy_preview_is_independent_of_ram(durable, expected):
    row = {
        "disk_tokens": durable,
        "disk_status": "Compatible",
        "disk_reason": "ok",
        "context_tokens": 100,
        "cold_tokens": 0,
        "id": KEY,
    }
    kv.disk_reuse(row, "qwen3.8", {}, {}, {"matched": 100}, False)
    assert row["reuse_status"] == expected
    assert row.get("disk_cold_tokens") == (None if durable is None else 100 - durable)


def test_legacy_revision_scopes_chat_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "state/qwen3.8"
    registry = tmp_path / ".config/aimgr/registry.json"
    registry.parent.mkdir(parents=True)
    registry.write_text(
        json.dumps(
            {
                "workers": {"qwen38": {"model": "legacy"}},
                "contract": {
                    "cache_root": str(root),
                    "data_abi": "abi",
                    "runtime_abi": "runtime",
                },
            }
        )
    )
    base = tmp_path / "snapshots/qwen3.8/abi/data/qwen-chat-cache-v1"
    for chat in ("a", "b"):
        directory = base / chat
        directory.mkdir(parents=True)
        (directory / "chat.json").write_text(
            json.dumps({"id": chat, "generation": "x"})
        )
        (directory / "object.qkv").write_bytes(b"test")
    before = kv.deployment.legacy_revision(root)
    (base / "a/object.qkv").write_bytes(b"edit")
    after = kv.deployment.legacy_revision(root)
    assert before["revision"] != after["revision"]
    assert before["chat_revisions"]["b"] == after["chat_revisions"]["b"]
    assert before["chat_revisions"]["a"] != after["chat_revisions"]["a"]
    (base / "symlink").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        kv.deployment.legacy_revision(root)


def test_closed_measurement_must_still_match_the_worker_and_client(private_index):
    model = "qwen4-test"
    key = hashlib.sha256((model + ":" + KEY).encode()).hexdigest()
    path = private_index / ("preview-" + key + ".json")
    measurement = {
        "revision": "stable",
        "session": KEY,
        "model": model,
        "transcript": "stamp",
        "sdk": "a",
        "extensions": "b",
        "total": 100,
        "disk": 70,
        "matched": 99,
        "context": 98,
    }
    path.write_text(json.dumps(measurement))
    path.chmod(0o600)
    session = {
        "session_hash": KEY,
        "client_stamp": store.digest(["a", "b"]),
        "transcript": "stamp",
        "project_changed_ns": 0,
    }
    check = kv.index.closed_measurement
    assert check(session, model, "stable")["disk"] == 70
    assert check(session, model, "changed") is None
    assert (
        check(
            {**session, "project_changed_ns": path.stat().st_mtime_ns + 1},
            model,
            "stable",
        )
        is None
    )
    assert check({**session, "active_processes": [{"pid": 1}]}, model, "stable") is None
    assert check({**session, "transcript": "other"}, model, "stable") is None
    assert check({**session, "client_stamp": "other"}, model, "stable") is None
    path.chmod(0o644)
    assert check(session, model, "stable") is None


def test_shared_pool_absence_is_not_a_cold_prediction():
    session = {"used": True, "last_turn_tokens": 2048, "local_generation": "initial"}
    disk = {"qwen4": {"labels": {}}, "local": {"qwen4": {KEY: session}}}
    row = next(kv.chat_rows("qwen4", disk, {}))
    assert row["reuse_status"] == "No snapshot"
    assert "disk_cold_tokens" not in row
    assert "disk_matched_tokens" not in row


def test_clean_never_touches_native_pool_or_protected_labels(tmp_path, monkeypatch):
    from qwen_r9700_lab import kv_cache_clean as clean

    identity, fingerprint = next(iter(store.QUALIFIED.items()))
    monkeypatch.setattr(kv.deployment, "deployment", lambda: ("model", identity, tmp_path))
    for path in store.POOL_FILES:
        (tmp_path / path).write_bytes(b"unchanged")
    candidates = [KEY, "b" * 64, "c" * 64, "d" * 64]
    assert len(set(candidates)) == 4
    labels = {}
    for key in candidates:
        label = tmp_path / ("coherence-" + key)
        label.write_bytes(b"123 456\n")
        labels[key] = label.stat().st_mtime
    checks = {k: ("Incomplete", "missing") for k in candidates}
    checks[candidates[2]] = ("Partial", "intact prefix")
    report = {
        "checks": checks,
        "fingerprint": fingerprint,
        "issues": [],
        "labels": labels,
        "saved_tokens": dict(zip(candidates, [0, 0, 256, None], strict=True)),
    }
    monkeypatch.setattr(store, "inspect_store", lambda *_: report)
    protected = {"qwen4": [KEY]}

    def run(apply):
        return clean.run(["orphaned"], protected, apply, host=kv.deployment)

    preview = run(False)
    assert [r["id"] for r in preview["entries"]] == [candidates[1]]
    target = tmp_path / ("coherence-" + candidates[1])
    stats = {
        "model": "model",
        "in_flight": 0,
        "waiting": 0,
        "running": 0,
        "requests": [],
    }
    inventory = {
        "enabled": True,
        "cache_revision": "rev",
        "sessions": [{"label": target.name}],
    }
    monkeypatch.setattr(
        kv.deployment, "get", lambda path: {"/v1/chat/stats": stats, "/v1/chat/sessions": inventory}[path]
    )
    with clean.lease(tmp_path / "LOCK") as locked:
        assert locked
        assert run(True)["entries"] == [] and target.exists()
        inventory["sessions"] = []
        stats["in_flight"] = 1
        assert run(True)["errors"] and target.exists()
        stats["in_flight"] = 0
        assert run(True)["entries"] == preview["entries"]
    assert not target.exists()
    assert all(
        (tmp_path / path).read_bytes() == b"unchanged" for path in store.POOL_FILES
    )
    assert all(
        (tmp_path / ("coherence-" + key)).exists()
        for key in candidates
        if key != candidates[1]
    )


def test_clean_default_cli_and_empty_session(
    tmp_path, monkeypatch, capsys, private_index
):
    path = tmp_path / "session.jsonl"
    path.write_text(
        '{"type":"session","id":"empty","cwd":"/desk"}\n'
        '{"type":"model_change","modelId":"qwen4-35b-a3b-uncensored"}\n'
    )
    monkeypatch.setattr(kv, "project_roots", lambda: [tmp_path])
    disk = {"errors": [], "qwen4": {}}
    kv.local_metadata([tmp_path], disk)
    assert list(kv.chat_rows("qwen4", disk, {})) == []

    def remote(categories, protected, apply):
        assert not apply and categories == ["orphaned"]
        assert protected["qwen4"] == [hashlib.sha256(b"empty").hexdigest()]
        return {"dry_run": True, "entries": [], "errors": []}

    monkeypatch.setattr(kv, "clean_remote", remote)
    assert kv.main(["clean", "--json", "--model", "qwen4"]) == 0
    assert json.loads(capsys.readouterr().out)["dry_run"]
    assert path.exists()
    path.write_text("invalid")
    assert kv.main(["clean", "--apply", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["errors"]


@pytest.mark.parametrize(
    "argv",
    [
        ["clean", "--no-sessions"],
        ["list", "--apply"],
        ["clean", "--apply", "--dry-run"],
        ["clean", "--category", "synthetic", "--model", "qwen4"],
        ["clean", "--chat", "x"],
        ["clean", "--ap"],
    ],
)
def test_clean_rejects_unsafe_options(argv):
    with pytest.raises(SystemExit) as thrown:
        kv.main(argv)
    assert thrown.value.code == 2


@pytest.mark.parametrize(
    "when", ["before", "after", "both", "journal", "revision", "offline", "failure"]
)
def test_label_publication_during_cleanup(tmp_path, monkeypatch, when):
    from qwen_r9700_lab import kv_cache_clean as clean

    label = tmp_path / LABEL
    label.write_bytes(b"123 456\n")
    for name in store.POOL_FILES:
        (tmp_path / name).write_bytes(b"initial")
    pool = clean.pool_stamp(tmp_path)
    stamp = store.file_stamp(label)
    rename = type(label).rename

    def publish(name, contents):
        temp = tmp_path / ".session-123456"
        temp.write_bytes(contents)
        temp.replace(name)

    def race(path, staged):
        if when in ("before", "both"):
            publish(path, b"789 123\n")
        rename(path, staged)
        if when in ("after", "both"):
            publish(path, b"333 444\n")
        if when == "journal":
            (tmp_path / "journal.bin").write_bytes(b"updated")

    def view(_):
        if when == "failure":
            raise OSError("worker vanished")
        return ("changed" if when == "revision" else "original", set())

    monkeypatch.setattr(type(label), "rename", race)
    monkeypatch.setattr(kv.deployment, "live_view", view)

    def retire():
        return clean.retire_label(
            kv.deployment,
            label,
            stamp,
            pool,
            "model",
            None if when == "offline" else ("original", set()),
        )

    if when == "failure":
        with pytest.raises(OSError, match="worker vanished"):
            retire()
    else:
        reason = retire()
        assert bool(reason) == (when in ("before", "both", "journal", "revision"))
    if when in ("after", "both"):
        assert label.read_bytes() == b"333 444\n"
    elif when == "before":
        assert label.read_bytes() == b"789 123\n"
    elif when == "offline":
        assert not label.exists()
    else:
        assert label.read_bytes() == b"123 456\n"
    assert not list(tmp_path.glob(".aimgr-clean-*"))


def test_clean_recovers_interrupted_rename_before_protecting_label(
    tmp_path, monkeypatch
):
    from qwen_r9700_lab import kv_cache_clean as clean

    for name in store.POOL_FILES:
        (tmp_path / name).write_bytes(b"initial")
    staged = tmp_path / (".aimgr-clean-" + LABEL)
    staged.write_bytes(b"123 456\n")
    monkeypatch.setattr(
        store,
        "inspect_store",
        lambda *_: {
            "issues": [],
            "fingerprint": "verified",
            "checks": {KEY: ("Incomplete", "missing")},
        },
    )
    with pytest.raises(ValueError, match="Interrupted"):
        clean.clean_labels(kv.deployment, tmp_path, "model", "verified", True, [KEY], False, [])
    assert staged.exists()
    clean.clean_labels(kv.deployment, tmp_path, "model", "verified", True, [KEY], True, [])
    assert not staged.exists()
    assert (tmp_path / LABEL).read_bytes() == b"123 456\n"


@pytest.mark.parametrize("model", ["qwen4", "qwen3.8"])
def test_disk_storage_zero_requires_a_complete_inventory(model):
    session = {"local_generation": "g", "used": True}
    local = {"local": {model: {KEY: session}}}

    def row(**info):
        return next(
            kv.chat_rows(
                model, {**local, model: {"labels": {}, "chats": [], **info}}, {}
            )
        )

    assert row()["disk_bytes"] == 0
    assert "disk_bytes" not in next(kv.chat_rows(model, local, {}))
    for info in ({"checking": True}, {"changed": True}, {"issues": ["missing"]}):
        assert "disk_bytes" not in row(**info)
    assert kv.disk_size(0) == "0 B"
    assert kv.disk_size(164) == "164 B"
    assert kv.disk_size(2030317728) == "1.89 GiB"
    assert kv.disk_size(None) == "-"


def test_old_generation_reports_all_bytes_despite_invalidation():
    disk = {
        "local": {"qwen3.8": {KEY: {"local_generation": "current", "used": True}}},
        "qwen3.8": {
            "chats": [
                {
                    "id": KEY,
                    "abi": "v1",
                    "generation": "old",
                    "state": "ready",
                    "disk_bytes": 12345678,
                }
            ]
        },
    }
    row = next(kv.chat_rows("qwen3.8", disk, {}))
    assert row["reuse_status"] == "Invalidated"
    assert row["disk_bytes"] == 12345678


def test_drive_refresh_independent_of_cached_inventory(
    private_index, tmp_path, monkeypatch
):
    args = options(tmp_path)
    args.models = ["qwen3.8"]
    args.inventory_interval = 30
    monkeypatch.setattr(kv, "revisions", lambda *_: {"qwen3.8": {"revision": "stable"}})
    monkeypatch.setattr(kv, "local_metadata", lambda *_: None)
    kv.index.remember(
        "ai",
        "qwen3.8",
        "stable",
        {
            "drive": {"available": True, "host_written_bytes_since_boot": 1},
            "traffic": {"read_file_bytes": 12},
            "chats": [],
        },
    )
    assert "drive" not in kv.index.read("ai-qwen3.8")["info"]
    for value in (2, 3):
        monkeypatch.setattr(
            kv,
            "drive_probe",
            lambda _, n=value: {"available": True, "host_written_bytes_since_boot": n},
        )
        data = kv.collect_disk(args)["qwen3.8"]
        assert (
            data["index_hit"]
            and data["drive"]["host_written_bytes_since_boot"] == value
        )
    monkeypatch.setattr(kv, "drive_probe", lambda _: {"available": False})
    assert kv.collect_disk(args)["qwen3.8"]["drive"] == {"available": False}
