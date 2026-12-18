"""Maintenance for chat-owned snapshots. Executed locally or via aimgr's SSH helper."""

import contextlib
import os
import re
import sqlite3
import struct
import tempfile
from pathlib import Path

from . import kv_cache_clean as clean
from . import kv_cache_store as native

SCHEMA = """
PRAGMA page_size=4096;
PRAGMA auto_vacuum=INCREMENTAL;
PRAGMA journal_mode=WAL;
PRAGMA synchronous=FULL;
CREATE TABLE config(id INTEGER PRIMARY KEY CHECK(id=1),abi TEXT NOT NULL,version INTEGER NOT NULL,budget INTEGER NOT NULL);
CREATE TABLE objects(store INTEGER,slot INTEGER,k BLOB NOT NULL,record BLOB NOT NULL,size INTEGER NOT NULL,
 PRIMARY KEY(store,slot),UNIQUE(store,k)) WITHOUT ROWID;
CREATE TABLE payloads(id INTEGER PRIMARY KEY,data BLOB NOT NULL);
CREATE TABLE heads(label TEXT PRIMARY KEY,tip BLOB NOT NULL,tokens INTEGER NOT NULL,
 updated_ns INTEGER NOT NULL,blocks BLOB NOT NULL,checkpoints BLOB NOT NULL);
"""


def geometry(tier):
    return [
        int(re.search(r"\bpayload=(\d+)", tier["fields"][name])[1])
        for name in ("entry", "snapshot")
    ]


def checksum(data, n):
    value = 0xFFFFFFFF
    if native.fast_crc:
        value = native.fast_crc(value, data, n)
    else:
        for byte in memoryview(data)[:n]:
            value = (value >> 8) ^ native.CRC32C[(value ^ byte) & 255]
    return value ^ 0xFFFFFFFF


def verify_page(data, record, size, fp):
    header = data[-256:]
    if (
        len(data) != native.pitch(size)
        or not native.sealed(header, b"RKVS")
        or struct.unpack_from("<HBxQ16s", header, 4) != (1, record[5], size, fp)
        or header[32:72] != record[32:72]
        or header[7] != record[6]
        or header[72 : 72 + 4 * record[6]] != record[72 : 72 + 4 * record[6]]
        or checksum(data, size) != struct.unpack_from("<I", header, 144)[0]
    ):
        raise ValueError("Invalid snapshot object or payload checksum")


def import_branch(db, key, tokens, journal, index, pools, sizes, fp, block):
    try:
        from compression import zstd
    except ImportError:
        import zstandard as zstd

    tip = key
    groups = [bytearray(), bytearray()]
    for depth in reversed(range(tokens // block)):
        entry = native.journal_record(journal, index[0][key])
        if entry[6] != block or struct.unpack_from("<q", entry, 64)[0] != depth:
            raise ValueError("Discontinuous native prefix")
        for s in (0, 1):
            if s and key not in index[1]:
                continue
            record = native.journal_record(journal, index[s][key])
            if s and struct.unpack_from("<q", record, 64)[0] != (depth + 1) * block:
                raise ValueError("Checkpoint depth mismatch")
            slot = struct.unpack_from("<i", record, 8)[0]
            groups[s].extend(record[8:12])
            if db.execute(
                "SELECT 1 FROM objects WHERE store=? AND slot=? AND k=?", (s, slot, key)
            ).fetchone():
                continue
            pitch = native.pitch(sizes[s])
            data = os.pread(pools[s].fileno(), pitch, slot * pitch)
            verify_page(data, record, sizes[s], fp)
            encoded = zstd.compress(data, level=1)
            if len(encoded) >= pitch:
                encoded = data
            db.execute(
                "INSERT INTO objects VALUES(?,?,?,?,?)",
                (s, slot, key, record, len(encoded)),
            )
            db.execute("INSERT INTO payloads VALUES(?,?)", ((s << 32) + slot, encoded))
            if db.total_changes % 1024 < 2:
                db.commit()
        key = entry[48:64]
    if key != bytes(16) or tip not in index[1]:
        raise ValueError("Incomplete snapshot")
    return groups


def migrate(source, dest, expected):
    """Build a new, unpublished store. Refuse mixed views of a changing source."""
    source, dest = Path(source), Path(dest)
    tier = native.read_tier(source / "tier.json")
    if not tier or tier["sha256"] != expected or dest.exists() or dest.is_symlink():
        raise ValueError("Expected a qualified source and a fresh destination")

    def stamps():
        return {
            p.name: native.file_stamp(p)
            for p in source.iterdir()
            if native.LABEL.fullmatch(p.name) or p.name in native.POOL_FILES
        }

    before = stamps()
    fp = bytes.fromhex(expected)[:16]
    sizes = geometry(tier)
    block = int(re.search(r"\bblock=(\d+)", tier["fields"]["entry"])[1])
    with (
        tempfile.TemporaryDirectory(dir=dest.parent) as tmp,
        contextlib.ExitStack() as stack,
    ):
        root = Path(tmp) / "tier"
        root.mkdir(mode=0o700)
        for name, content in (
            ("tier.json", (source / "tier.json").read_bytes()),
            ("LOCK", b""),
            (native.CHAT_DB, b""),
        ):
            clean.cache.atomic_write(root / name, content)
        db = stack.enter_context(
            contextlib.closing(native.chat_database(root, writable=True))
        )
        db.executescript(SCHEMA)
        # Keep the v1 config schema. Zero marks a store without an application quota.
        db.execute("INSERT INTO config VALUES(1,?,1,0)", (expected,))
        journal = stack.enter_context(native.regular(source / "journal.bin"))
        pools = [
            stack.enter_context(native.regular(source / p))
            for p in ("blocks.bin", "ckpts.bin")
        ]
        index = native.replay(
            journal,
            [
                os.fstat(p.fileno()).st_size // native.pitch(size)
                for p, size in zip(pools, sizes, strict=True)
            ],
        )
        imported = skipped = 0
        for label, stat in before.items():
            if not native.LABEL.fullmatch(label):
                continue
            for key in native.session_tips(source / label):
                count, _ = native.saved_prefix(
                    key, journal, index, pools, sizes, fp, block
                )
                if not count:
                    continue
                while True:
                    page = native.journal_record(journal, index[0][key])
                    if (struct.unpack_from("<q", page, 64)[0] + 1) * block == count:
                        break
                    key = page[48:64]
                groups = import_branch(
                    db, key, count, journal, index, pools, sizes, fp, block
                )
                db.execute(
                    "INSERT INTO heads VALUES(?,?,?,?,?,?)",
                    (label, key, count, stat[3], *groups),
                )
                db.commit()
                imported += 1
                break
            else:
                skipped += 1
        db.commit()
        stack.close()
        if before != stamps():
            raise ValueError("Pool changed during migration. Retry in a quiet gap")
        summary = native.inspect_chats(root, expected)
        if len(summary["saved_tokens"]) != imported:
            raise ValueError("Migrated manifests failed verification")
        clean.cache.sync_directory(root)
        if dest.exists() or dest.is_symlink():
            raise ValueError("Destination already exists")
        root.rename(dest)
        clean.cache.sync_directory(dest.parent)
    return {
        "imported": imported,
        "incomplete": skipped,
        "allocated": summary["allocated_bytes"],
    }


def maintain(root, expected, chat=None, *, apply=False, clear=False):
    """Offline mark and sweep. A targeted delete removes only the selected head's last references."""
    if clear and chat is not None:
        raise ValueError("Cannot clear a filtered store")
    if chat is not None and not re.fullmatch("[a-f0-9]{64}", chat):
        raise ValueError("Provide the complete chat ID")
    gate = clean.lease(root / "LOCK") if apply else contextlib.nullcontext(True)
    with (
        gate as held,
        contextlib.closing(native.chat_database(root, writable=apply)) as db,
    ):
        if not held:
            raise ValueError(
                "Worker owns this store. Stop the worker before applying changes"
            )
        db.execute("BEGIN IMMEDIATE" if apply else "BEGIN")
        abi, _budget, block = native.chat_config(db, root)
        if abi != expected:
            raise ValueError("Unqualified snapshot deployment")
        heads = list(native.chat_heads(db, block))
        if chat is not None and not any(key == chat for key, *_ in heads):
            raise ValueError("No published snapshot for this chat")
        keep = [set(), set()]
        target = [set(), set()]
        if not clear:
            for key, _, _, _, groups in heads:
                for s, slots in enumerate(groups):
                    (target if key == chat else keep)[s].update(slots)
        remove = []
        total = 0
        # Fail closed if any manifest references an absent or malformed chain.
        for s in (0, 1):
            objects = {}
            for slot, k, record, size in db.execute(
                "SELECT slot,k,record,size FROM objects WHERE store=?", (s,)
            ):
                if (
                    not native.sealed(record, b"RKJR")
                    or record[32:48] != k
                    or record[5] != s
                    or struct.unpack_from("<i", record, 8)[0] != slot
                ):
                    raise ValueError("Damaged object index")
                objects[slot] = record
                if slot not in keep[s] and (chat is None or slot in target[s]):
                    remove.append((s, slot))
                    total += size
            for _, tip, count, _, groups in heads:
                key = tip
                for i, slot in enumerate(groups[s]):
                    rec = objects.get(slot)
                    if not rec:
                        raise ValueError("Missing manifest object")
                    pos = struct.unpack_from("<q", rec, 64)[0]
                    if not s:
                        if (
                            rec[32:48] != key
                            or pos != count // block - 1 - i
                            or rec[6] != block
                        ):
                            raise ValueError("Invalid block chain")
                        key = rec[48:64]
                    elif (not i and (pos != count or rec[32:48] != tip)) or pos > count:
                        raise ValueError("Invalid checkpoint")
                if not s and key != bytes(16):
                    raise ValueError("Invalid chain root")
        if apply:
            if clear:
                # This qualified DB belongs to one deployment. Keep config and
                # schema in place while removing shared and unpublished data once.
                db.execute("DELETE FROM heads")
                db.execute("DELETE FROM objects")
                db.execute("DELETE FROM payloads")
            else:
                if chat is not None:
                    db.execute(
                        "DELETE FROM heads WHERE label=?", ("coherence-" + chat,)
                    )
                db.executemany("DELETE FROM objects WHERE store=? AND slot=?", remove)
                db.executemany(
                    "DELETE FROM payloads WHERE id=?",
                    (((s << 32) + slot,) for s, slot in remove),
                )
            db.commit()
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            # Incremental vacuum releases pages without a second full-size copy.
            db.execute("PRAGMA incremental_vacuum").fetchall()
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        result = {"objects": len(remove), "exclusive_bytes": total, "applied": apply}
        if clear:
            result["chats"] = len(heads)
        return result


def deduplicate(paths, apply):
    """Share immutable QKV files only after comparing every encoded byte under the engine lock."""
    import secrets

    candidates = {}
    shared = skipped = 0
    for path in paths:
        st = path.lstat()
        with native.regular(path) as handle:
            header = handle.read(clean.cache.HEADER.size)
        if len(header) != clean.cache.HEADER.size or header[:8] not in (
            b"QWENKV1Z",
            b"QWENKV1R",
        ):
            skipped += 1
            continue
        key = st.st_dev, st.st_size, header
        other = candidates.setdefault(key, path)
        if other == path or other.samefile(path):
            continue
        with native.regular(path) as a, native.regular(other) as b:
            if any(
                chunk != b.read(len(chunk))
                for chunk in iter(lambda: a.read(1 << 20), b"")
            ):
                skipped += 1
                continue
        if st.st_nlink == 1:
            shared += st.st_size
        if apply:
            temp = path.with_name(".pending-" + secrets.token_hex(16))
            os.link(other, temp, follow_symlinks=False)
            try:
                os.replace(temp, path)
                clean.cache.sync_directory(path.parent)
            finally:
                temp.unlink(missing_ok=True)
    return shared, skipped


def legacy_stores(root, chat, stack, *, apply, preview_clear=False):
    """Validate all targeted namespaces before writing. Keep locks until completion."""
    cache = clean.cache
    snapshots = cache.snapshot_directory(root)
    if snapshots.resolve(strict=True) != snapshots or root.resolve(strict=True) != root:
        raise ValueError("Unsafe Qwen3.8 store")
    if apply and not stack.enter_context(
        clean.lease(root / ".snapshot-retirement.lock", create=True)
    ):
        raise ValueError("Qwen3.8 maintenance busy")
    groups = []
    for namespace in sorted(snapshots.iterdir()):
        if not cache.ID.fullmatch(namespace.name):
            continue
        cache.real_directory(namespace)
        data = namespace / "data"
        if data.is_symlink():
            raise ValueError("Unsafe Qwen3.8 data directory")
        managed = data / cache.FORMAT
        if not managed.exists() and not managed.is_symlink():
            continue
        cache.real_directory(managed)
        if chat and not (managed / chat).is_dir():
            continue
        if not preview_clear and not stack.enter_context(
            clean.lease(managed / ".engine.lock")
        ):
            raise ValueError(
                "Qwen3.8 owns this namespace. Stop the worker before applying changes"
            )
        group = []
        for directory in sorted(managed.iterdir()):
            if not cache.ID.fullmatch(directory.name) or (
                chat and directory.name != chat
            ):
                continue
            cache.real_directory(directory)
            info = cache._maintenance_json(directory / "chat.json")
            if info["id"] != directory.name:
                raise ValueError("Wrong chat manifest")
            store = cache.ChatStore(data, info, create=False)
            stack.enter_context(store.lock(exclusive=not preview_clear, preview=True))
            if info != store.metadata(preview=True):
                raise ValueError("Chat changed")
            cache.real_directory(store.generation)
            paths = [
                p
                for p in cache._owned_test_files(directory)
                if cache.KEY.fullmatch(p.name)
                or (
                    p.parent.parent == store.generations
                    and p.name.startswith(".pending-")
                )
            ]
            if info.get("status") == "purged":
                if paths or info.get("head") or info.get("fallback"):
                    raise ValueError(
                        "Incomplete Qwen3.8 retirement. Finish cleanup before clearing"
                    )
                continue
            group.append((store, info, paths))
        groups.append(group)
    if chat and not groups:
        raise ValueError("No snapshot found")
    return groups


def empty_chat(store, info):
    # Preserve identity, retirement guards and the separate lifetime I/O file.
    store._collect(
        {
            **clean.cache.identity(info),
            "format": clean.cache.FORMAT,
            "status": "empty",
            "tokens": 0,
            "head": [],
            "retired_generations": info.get("retired_generations", []),
        }
    )


def exclusive_size(paths):
    # Count each inode once, and only if this operation removes all its links.
    remaining = {}
    total = 0
    for path in paths:
        st = path.lstat()
        key = (st.st_dev, st.st_ino)
        links = remaining.get(key, st.st_nlink) - 1
        if links:
            remaining[key] = links
        else:
            total += st.st_size
    return total


def legacy(root, operation, chat, apply):
    if operation == "delete" and not clean.cache.ID.fullmatch(chat or ""):
        raise ValueError("Provide the complete chat ID")
    if operation not in ("delete", "dedupe"):
        raise ValueError("Unsupported operation")
    shared = skipped = 0
    with contextlib.ExitStack() as stack:
        groups = legacy_stores(root, chat, stack, apply=apply)
        if operation == "delete":
            shared = exclusive_size(
                p for group in groups for _, _, paths in group for p in paths
            )
            if apply:
                for group in groups:
                    for store, info, _ in group:
                        empty_chat(store, info)
        else:
            for group in groups:
                paths = [
                    p
                    for _, _, files in group
                    for p in files
                    if clean.cache.KEY.fullmatch(p.name)
                ]
                gained, invalid = deduplicate(paths, apply)
                shared += gained
                skipped += invalid
    return {
        "namespaces": len(groups),
        "exclusive_bytes": shared,
        "skipped": skipped,
        "applied": apply,
    }


def native_maintenance(chat, apply, *, host, clear=False):
    if host is None:
        raise ValueError("Snapshot maintenance requires a verified deployment")
    _, identity, root = host.deployment()
    if identity not in native.QUALIFIED or not (root / native.CHAT_DB).exists():
        raise ValueError("This worker has no qualified chat store")
    try:
        return maintain(
            root, native.QUALIFIED[identity], chat, apply=apply, clear=clear
        )
    except sqlite3.Error as exc:
        raise ValueError(f"Chat store maintenance failed: {exc}") from exc


def clear_snapshots(model, apply, *, host):
    if model not in ("qwen4", "qwen3.8", "all"):
        raise ValueError("Select qwen4, qwen3.8 or all")
    results = {}
    with contextlib.ExitStack() as stack:
        targets = []
        if model in ("all", "qwen3.8"):
            groups = legacy_stores(
                Path(clean.cache.DEFAULT_ROOT),
                None,
                stack,
                apply=apply,
                preview_clear=not apply,
            )
            targets = [
                (store, info, paths)
                for group in groups
                for store, info, paths in group
                if paths
                or info.get("head")
                or info.get("fallback")
                or info.get("status") != "empty"
            ]
            results["qwen3.8"] = {
                "chats": len({info["id"] for _, info, _ in targets}),
                "objects": sum(len(paths) for _, _, paths in targets),
                "exclusive_bytes": exclusive_size(
                    p for _, _, paths in targets for p in paths
                ),
                "applied": apply,
            }
        # Hold every legacy lease through the native lock and chain checks.
        # A busy or invalid store therefore blocks both before any head changes.
        if model in ("all", "qwen4"):
            results["qwen4"] = native_maintenance(None, apply, host=host, clear=True)
        if apply:
            for store, info, _ in targets:
                empty_chat(store, info)
    return {
        "applied": apply,
        "models": results,
        "exclusive_bytes": sum(row["exclusive_bytes"] for row in results.values()),
    }


def run(model, operation, chat, apply, *, host=None):
    if operation == "clear":
        if chat is not None:
            raise ValueError("Cannot clear a filtered store")
        return clear_snapshots(model, apply, host=host)
    if model == "qwen3.8":
        return legacy(Path(clean.cache.DEFAULT_ROOT), operation, chat, apply)
    if (
        model != "qwen4"
        or operation not in ("delete", "gc")
        or (operation == "delete") != bool(chat)
    ):
        raise ValueError("Use delete ID, clear or gc for Qwen4")
    return native_maintenance(chat, apply, host=host)


if __name__ == "__main__":
    # The timer must never stop a worker or interfere with admission.
    try:
        print(run("qwen3.8", "dedupe", None, True))
    except (BlockingIOError, ValueError) as exc:
        if not isinstance(exc, BlockingIOError) and str(exc) not in (
            "Qwen3.8 owns this namespace",
            "Qwen3.8 maintenance busy",
        ):
            raise
        print("Worker or maintenance busy. Deferred to the next check.")
