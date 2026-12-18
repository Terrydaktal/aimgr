import fcntl
import hashlib
import json
import struct
from types import SimpleNamespace

import pytest

from qwen_r9700_lab import kv_cache, kv_snapshot
from qwen_r9700_lab import kv_cache_store as native

HOST = SimpleNamespace(deployment=None)

A = "a" * 64
B = "b" * 64


def seal(data):
    return data[:-4] + struct.pack(
        "<I", kv_snapshot.checksum(bytes(data), len(data) - 4)
    )


def pool(root):
    root.mkdir()
    fields = {"entry": "block=4 payload=20", "snapshot": "payload=20 interval=2"}
    canonical = "format=RKVJ1\n" + "".join(f"{k}={v}\n" for k, v in fields.items())
    abi = hashlib.sha256(canonical.encode()).hexdigest()
    (root / "tier.json").write_text(
        json.dumps({"format": "RKVJ1", "fields": fields, "sha256": abi})
    )
    (root / "LOCK").touch()
    records = bytearray()
    for s, name in enumerate(("blocks.bin", "ckpts.bin")):
        record = bytearray(128)
        struct.pack_into(
            "<4sBBHi4xQ8xQQQQq",
            record,
            0,
            b"RKJR",
            1,
            s,
            0 if s else 4,
            0,
            1,
            1,
            2,
            0,
            0,
            4 if s else 0,
        )
        records += seal(record)
        header = bytearray(256)
        struct.pack_into(
            "<4sHBBQ16sQQ16xq",
            header,
            0,
            b"RKVS",
            1,
            s,
            record[6],
            20,
            bytes.fromhex(abi)[:16],
            1,
            2,
            4 if s else 0,
        )
        struct.pack_into("<I", header, 144, kv_snapshot.checksum(bytes(20), 20))
        (root / name).write_bytes(bytes(4096 - 256) + seal(header))
    (root / "journal.bin").write_bytes(records)
    for key in (A, B):
        (root / ("coherence-" + key)).write_text("1 2\n")
    (root / ("coherence-" + "c" * 64)).write_text("3 4\n")
    return abi


def test_migration_sharing_and_delete(tmp_path):
    source, dest = tmp_path / "old", tmp_path / "new"
    abi = pool(source)
    result = kv_snapshot.migrate(source, dest, abi)
    assert result["imported"] == 2 and result["incomplete"] == 1
    report = native.inspect_store(dest, abi)
    assert report["saved_tokens"] == {A: 4, B: 4}
    assert report["budget_bytes"] is None
    assert not any("budget" in issue for issue in report["issues"])
    item = report["label_usage"][A]
    assert 0 < item["shared_bytes"] < 8192
    assert item["exclusive_bytes"] == item["label_bytes"]
    assert not native.inspect_store(dest, "d" * 64)["saved_tokens"]
    assert kv_snapshot.maintain(dest, abi, A)["objects"] == 0
    assert kv_snapshot.maintain(dest, abi)["objects"] == 0
    with (dest / "LOCK").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="owns"):
            kv_snapshot.maintain(dest, abi, A, apply=True)
    assert kv_snapshot.maintain(dest, abi, A, apply=True)["objects"] == 0
    report = native.inspect_store(dest, abi)
    assert report["saved_tokens"] == {B: 4}
    assert report["label_usage"][B]["shared_bytes"] == 0
    assert kv_snapshot.maintain(dest, abi, B, apply=True)["objects"] == 2
    assert not native.inspect_store(dest, abi)["labels"]
    assert (source / ("coherence-" + A)).exists()


def test_migration_rejects_bad_payload_and_changed_pool(tmp_path, monkeypatch):
    root = tmp_path / "old"
    dest = tmp_path / "new"
    abi = pool(root)
    with (root / "blocks.bin").open("r+b") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="payload checksum"):
        kv_snapshot.migrate(root, dest, abi)
    assert not dest.exists()
    with (root / "blocks.bin").open("r+b") as f:
        f.write(bytes(1))
    original = kv_snapshot.import_branch

    def race(*args):
        (root / "journal.bin").touch()
        return original(*args)

    monkeypatch.setattr(kv_snapshot, "import_branch", race)
    with pytest.raises(ValueError, match="changed"):
        kv_snapshot.migrate(root, dest, abi)
    assert not dest.exists()


def test_legacy_link_then_drop_one_snapshot(tmp_path):
    cache = kv_snapshot.clean.cache
    data = tmp_path / "snapshots" / A / "data"
    data.mkdir(parents=True)
    key = "g0-" + A + ".qkv"
    block = b"encoded fixture" * 200
    stores = []
    for chat in (A, B):
        store = cache.ChatStore(data, {"id": chat, "generation": B})
        store.activate()
        (store.managed / ".engine.lock").touch()
        assert store.write(key, memoryview(block))
        assert store.publish([key], 4, len(block))
        stores.append(store)
    a, b = stores
    assert kv_snapshot.legacy(tmp_path, "dedupe", None, False)["exclusive_bytes"] > 0
    assert not a.path(key).samefile(b.path(key))
    kv_snapshot.legacy(tmp_path, "dedupe", None, True)
    assert a.path(key).samefile(b.path(key))
    assert kv_snapshot.legacy(tmp_path, "delete", A, True)["exclusive_bytes"] == 0
    assert not a.path(key).exists()
    assert b.read(key, len(block)) == block
    assert a.write(key, memoryview(block))


def test_no_implicit_or_ambiguous_retirement(monkeypatch):
    calls = []
    monkeypatch.setattr(
        kv_cache,
        "maintenance_remote",
        lambda _, opts: calls.append(opts) or {"exclusive_bytes": 0},
    )
    assert kv_cache.main(["delete", A, "--model", "qwen4"]) == 0
    assert calls == [("qwen4", "delete", A, False)]
    for argv in (
        ["delete", A[:12], "--model", "qwen4"],
        ["delete", A],
        ["dedupe", "--model", "qwen4"],
    ):
        with pytest.raises(SystemExit):
            kv_cache.main(argv + ["--apply"])
    assert len(calls) == 1


def test_uncapped_snapshot_warns_only_for_low_disk_space(tmp_path, monkeypatch):
    source, dest = tmp_path / "old", tmp_path / "new"
    abi = pool(source)
    kv_snapshot.migrate(source, dest, abi)
    for free in (300, 26, 24):
        fs = SimpleNamespace(f_bavail=free << 18, f_frsize=4096)
        monkeypatch.setattr(native.os, "statvfs", lambda _, fs=fs: fs)
        report = native.inspect_store(dest, abi)
        assert report["available_bytes"] == free << 30
        assert bool(report["issues"]) == (free < 25)
        assert report["saved_tokens"] == {A: 4, B: 4}


@pytest.fixture
def both_stores(tmp_path, monkeypatch):
    old, db = tmp_path / "rollback", tmp_path / "native"
    abi = pool(old)
    kv_snapshot.migrate(old, db, abi)
    monkeypatch.setattr(HOST, "deployment", lambda: ("model", "fixture", db))
    monkeypatch.setattr(native, "QUALIFIED", {"fixture": abi})
    cache = kv_snapshot.clean.cache
    state = tmp_path / "state"
    state.mkdir()
    monkeypatch.setattr(cache, "DEFAULT_ROOT", str(state))
    monkeypatch.setattr(cache, "snapshot_directory", lambda root: root / "snapshots")
    data = state / "snapshots" / A / "data"
    data.mkdir(parents=True)
    key = "g0-" + A + ".qkv"
    block = b"test block" * 200
    stores = []
    for chat in (A, B, "c" * 64):
        store = cache.ChatStore(data, {"id": chat, "generation": B})
        store.activate()
        (store.managed / ".engine.lock").touch()
        if chat == "c" * 64:
            store.save_metadata(
                {**store.metadata(), "status": "purged", "retired_generations": [A]}
            )
        else:
            assert store.write(key, memoryview(block))
            assert store.publish([key], 4, len(block))
        stores.append(store)
    kv_snapshot.legacy(state, "dedupe", None, True)
    assert stores[0].path(key).samefile(stores[1].path(key))
    return db, abi, stores, key


@pytest.mark.parametrize("model", ["all", "qwen4", "qwen3.8"])
def test_clear_scoped_snapshot_data_only(both_stores, tmp_path, model):
    db, abi, (a, b, marker), key = both_stores
    legacy = model != "qwen4"
    native_selected = model != "qwen3.8"
    io = a.directory / "io.json"
    io.write_bytes(b'{"written_file_bytes":2345}')
    before = marker.metadata()
    preview = kv_snapshot.run(model, "clear", None, False, host=HOST)
    assert not preview["applied"]
    assert set(preview["models"]) == (
        {"qwen4", "qwen3.8"} if model == "all" else {model}
    )
    if legacy:
        old = preview["models"]["qwen3.8"]
        assert (old["chats"], old["objects"]) == (2, 2)
        assert old["exclusive_bytes"] == a.path(key).stat().st_size
    if native_selected:
        current = preview["models"]["qwen4"]
        assert (current["chats"], current["objects"]) == (2, 2)
        assert current["exclusive_bytes"] > 0
    assert a.path(key).exists() and len(native.inspect_store(db, abi)["labels"]) == 2
    result = kv_snapshot.run(model, "clear", None, True, host=HOST)
    assert result["applied"] and result["exclusive_bytes"] == preview["exclusive_bytes"]
    assert len(native.inspect_store(db, abi)["labels"]) == (0 if native_selected else 2)
    assert (tmp_path / "rollback" / ("coherence-" + A)).exists()
    assert a.path(key).exists() == b.path(key).exists() == (not legacy)
    assert marker.metadata() == before
    assert io.read_bytes() == b'{"written_file_bytes":2345}'
    assert kv_snapshot.run(model, "clear", None, False, host=HOST)["exclusive_bytes"] == 0
    if legacy:
        assert a.metadata()["status"] == "empty" and a.current()
        assert a.write(key, memoryview(b"new fill"))


@pytest.mark.parametrize("worker", ["qwen4", "qwen3.8"])
def test_clear_all_detects_busy_worker_before_deletion(both_stores, worker):
    db, abi, (a, b, _), key = both_stores
    lock = db / "LOCK" if worker == "qwen4" else a.managed / ".engine.lock"
    with lock.open() as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        assert kv_snapshot.run("all", "clear", None, False, host=HOST)["exclusive_bytes"] > 0
        with pytest.raises(ValueError, match="owns"):
            kv_snapshot.run("all", "clear", None, True, host=HOST)
    assert a.path(key).exists() and b.path(key).exists()
    assert len(native.inspect_store(db, abi)["labels"]) == 2


def test_clear_all_validates_later_chats_and_native_data_first(both_stores):
    db, abi, (a, b, _), key = both_stores
    unsafe = b.generation / "unknown"
    unsafe.symlink_to(a.path(key))
    with pytest.raises(ValueError, match="symlink"):
        kv_snapshot.run("all", "clear", None, True, host=HOST)
    assert a.path(key).exists() and len(native.inspect_store(db, abi)["labels"]) == 2
    unsafe.unlink()
    with native.chat_database(db, writable=True) as connection:
        connection.execute("UPDATE objects SET record = x'00'")
    with pytest.raises(ValueError, match="Damaged"):
        kv_snapshot.run("all", "clear", None, True, host=HOST)
    assert a.path(key).exists() and b.path(key).exists()


def test_clear_handles_fallback_and_outside_link(both_stores, tmp_path):
    _, _, (a, b, _), key = both_stores
    saved = tmp_path / "external"
    saved.hardlink_to(a.path(key))
    cache = kv_snapshot.clean.cache
    replacement = cache.ChatStore(a.root, {"id": A, "generation": A})
    replacement.activate()
    assert replacement.metadata()["fallback"]
    result = kv_snapshot.run("qwen3.8", "clear", None, True, host=HOST)
    assert result["exclusive_bytes"] == 0
    assert saved.exists() and not a.generation.exists() and not b.path(key).exists()
    assert replacement.metadata()["retired_generations"] == [B]
    assert "fallback" not in replacement.metadata()


def test_clear_cli_requires_explicit_scope_and_apply(monkeypatch, capsys):
    calls = []

    def remote(module, options):
        calls.append((module, options))
        return {"models": {}, "exclusive_bytes": 0, "applied": options[-1]}

    monkeypatch.setattr(kv_cache, "maintenance_remote", remote)
    for args in (
        [],
        ["--model", "qwen4", "--model", "all"],
        ["--model", "all", "--chat", "name"],
        ["--model", "all", "--sessions-root", "/tmp"],
        ["--model", "qwen4", A],
        ["--model", "all", "--category", "synthetic"],
        ["--model", "all", "--dry-run"],
    ):
        with pytest.raises(SystemExit):
            kv_cache.main(["clear", *args, "--apply"])
    assert calls == []
    assert kv_cache.main(["clear", "--model", "all", "--json"]) == 0
    assert not json.loads(capsys.readouterr().out)["applied"]
    assert kv_cache.main(["clear", "--model", "qwen38", "--apply"]) == 0
    assert calls == [
        ("kv_snapshot", ("all", "clear", None, False)),
        ("kv_snapshot", ("qwen3.8", "clear", None, True)),
    ]


def test_traffic_survives_snapshot_delete_gc_and_clear(both_stores):
    import contextlib

    db, abi, _, _ = both_stores
    assert "traffic" not in native.inspect_store(db, abi)
    with contextlib.closing(native.chat_database(db, writable=True)) as conn:
        conn.execute(
            "CREATE TABLE traffic(label TEXT PRIMARY KEY,read_bytes INTEGER,written_bytes INTEGER,since INTEGER)"
        )
        conn.executemany(
            "INSERT INTO traffic VALUES(?,?,?,unixepoch())",
            [("coherence-" + A, 100, 30), ("coherence-" + B, 20, 5), ("", 3, 1)],
        )
        conn.commit()
    for operation, chat in (("delete", A), ("gc", None), ("clear", None)):
        kv_snapshot.run("qwen4", operation, chat, True, host=HOST)
        disk = native.inspect_store(db, abi)
        assert disk["traffic"]["read_file_bytes"] == 123
        assert disk["traffic"]["written_file_bytes"] == 36
        assert disk["traffic"]["unattributed_read_bytes"] == 3
        assert disk["traffic"]["tracked_chats"] == 2
        rows = list(
            kv_cache.chat_rows(
                "qwen4",
                {
                    "qwen4": disk,
                    "local": {"qwen4": {A: {"local_generation": B, "used": True}}},
                },
                {},
            )
        )
        row = next(r for r in rows if r["id"] == A)
        assert (
            row["read_bytes"] == 100
            and row["written_bytes"] == row["traffic_bytes"] == 30
        )
        assert row["disk_bytes"] == 0
