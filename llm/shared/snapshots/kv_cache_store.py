"""Read Radiance snapshot formats from explicit paths and release identities."""

import contextlib
import ctypes
import hashlib
import json
import os
import re
import sqlite3
import stat
import struct
from collections import Counter
from pathlib import Path

LABEL = re.compile(r"coherence-([a-f0-9]{64})")
POOL_FILES = {"blocks.bin", "ckpts.bin", "journal.bin", "tier.json", "LOCK"}


def snapshot_path(command, model):
    # The snapshot compatibility release often differs from the executable release.
    sources = re.findall(r"(?:^|\s)(/[^\s:]+):/snapshots(?::[^\s]+)?(?=\s|$)", command)
    if len(sources) != 1 or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", model):
        raise ValueError("Cannot identify a unique Qwen4 snapshot mount and model")
    return Path(sources[0]) / model


# Qualified RKVJ1 fingerprint from qwen4-draft-window-disk-20261210.
# Tie it to the deployment independently of the store being inspected.
QUALIFIED = {
    # Explicit parking returns spare device pages to the driver. This build
    # reproduced the previous text and tool IDs from both disk continuations.
    "cd7ca8e55dff68877cdf65510011d1acc26efa8ca58e2032b90b948142e9435b": "06cf94baf2b056ccbf1038c7daa17f7616fc304173060ddf07ff84e9a8e81e65",
    # radiance-2.10.1-dc90f920297f4ff1, verified with two independent disk continuations.
    "834007ff8760fd01f66dc8a1a619b070f2aa74596137ecff15450bc6bbb87fa2": "06cf94baf2b056ccbf1038c7daa17f7616fc304173060ddf07ff84e9a8e81e65",
    # chat-traffic-52138b656ef4620a adds counters to the v1 SQLite store.
    "edf8c68205ef5a2cc1eaa764e1c9382781d2835ef2b05d8198c01f47f31bd536": "bfa1a6e318627dd930bcda654b6a31253c656648a14ef5464772ccaf63b04f71",
    # chat-store-4fc1fd80ad16e9f6 uses the existing store without a quota.
    "191eb9d78d5d6762bd8dd40726a3fdba7ec6f5f7dfe540b5a6a3e3f4d4995969": "bfa1a6e318627dd930bcda654b6a31253c656648a14ef5464772ccaf63b04f71",
    # chat-snapshots-c802a6df3f681fc1. Same sealed slot ABI, three live restores.
    "b883dcbbe5f2e9159f4db84ce25ea0da814e78c5775ff5b3df77aae8ef5ab036": "bfa1a6e318627dd930bcda654b6a31253c656648a14ef5464772ccaf63b04f71",
    "0a38badaba20a4c6b5ab0f428316f956426ca1deba7008219979f3ab94d49470": "bfa1a6e318627dd930bcda654b6a31253c656648a14ef5464772ccaf63b04f71",
}


def deployment_id(command, model):
    # Reproduce the worker's file identities without reading the weights.
    # Include environment, immutable image, config and reference executable.
    mounts = re.findall(r"(?:^|\s)(/[^\s:]+):(/[^\s:]+):ro\b", command)
    files = []
    for source, target in mounts:
        path = Path(source)
        if target == "/models":
            (path,) = path.glob("*.rad")
            target += "/" + path.name
        if target == "/etc/radiance.yaml":
            files.append((target, hashlib.sha256(path.read_bytes()).hexdigest()))
        else:
            info = path.stat()
            files.append((target, info.st_size, info.st_mtime_ns))
    options = re.findall(r"(?:-e |--env )([^\s]+)|(@sha256:[a-f0-9]{64})", command)
    identity = json.dumps([model, sorted(options), sorted(files)])
    return hashlib.sha256(identity.encode()).hexdigest()


def regular(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError("Expected regular snapshot file")
    return os.fdopen(fd, "rb")


def crc_entry(value):
    for _ in range(8):
        value = (value >> 1) ^ (0x82F63B78 if value & 1 else 0)
    return value


# Use the system CRC32C implementation where available. The portable
# fallback also covers hosts without e2fsprogs.
try:
    fast_crc = ctypes.CDLL("libext2fs.so.2").ext2fs_crc32c_le
    fast_crc.argtypes = (ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t)
    fast_crc.restype = ctypes.c_uint32
except (AttributeError, OSError):
    fast_crc = None
CRC32C = tuple(map(crc_entry, range(256)))


def sealed(record, magic):
    if not record.startswith(magic):
        return False
    crc = 0xFFFFFFFF
    if fast_crc is not None:
        crc = fast_crc(crc, record, len(record) - 4)
    else:
        for byte in record[:-4]:
            crc = (crc >> 8) ^ CRC32C[(crc ^ byte) & 255]
    return crc ^ 0xFFFFFFFF == int.from_bytes(record[-4:], "little")


def session_tips(path):
    with regular(path) as stream:
        raw = stream.read(257)
    if len(raw) > 256:
        return []
    keys = []
    for line in raw.splitlines()[:4]:
        if not re.fullmatch(rb"[0-9]{1,20} [0-9]{1,20}", line):
            return []
        hi, lo = map(int, line.split())
        if not (hi or lo) or max(hi, lo) >= 2**64:
            return []
        keys.append(struct.pack("<QQ", hi, lo))
    return keys


def journal_record(stream, offset):
    record = os.pread(stream.fileno(), 128, offset)
    if len(record) != 128 or not sealed(record, b"RKJR"):
        raise ValueError("Invalid journal record")
    return record


def replay(stream, capacities):
    # Index offsets rather than keeping token data in memory. A label may
    # point past its last surviving checkpoint, so we need the parent keys.
    end = os.fstat(stream.fileno()).st_size
    if sum(capacities) > 4_000_000:
        raise ValueError("Oversized journal index")
    slots = [[None] * capacity for capacity in capacities]
    index = [{}, {}]
    if end % 128:
        raise ValueError("Partial journal record")
    start = 0
    while start < end:
        chunk = stream.read(min(4 << 20, end - start))
        if not chunk or len(chunk) % 128:
            raise ValueError("Short journal read")
        for i, (kind, store, slot, key) in enumerate(
            struct.iter_unpack("<4xBB2xi20x16s80x", chunk)
        ):
            if kind == 3:
                continue
            offset = start + 128 * i
            if kind == 4:
                journal_record(stream, offset)
                for n in (0, 1):
                    if store in (255, n):
                        index[n].clear()
                        slots[n] = [None] * capacities[n]
                continue
            if store > 1 or not 0 <= slot < capacities[store]:
                continue
            addresses, keys = slots[store], index[store]
            old = addresses[slot]
            if kind == 2:
                if old and key in (old, bytes(16)):
                    addresses[slot] = None
                    del keys[old]
                continue
            if kind != 1 or key == bytes(16):
                continue
            if key in keys:
                previous = journal_record(stream, keys[key])
                prior, epoch = struct.unpack_from("<i4xQ", previous, 8)
                if epoch > struct.unpack_from("<Q", chunk, i * 128 + 16)[0]:
                    continue
                addresses[prior] = None
            if old:
                del keys[old]
            addresses[slot] = key
            keys[key] = offset
        start += len(chunk)
    return index


def pitch(payload):
    return (payload + 256 + 4095) // 4096 * 4096


def valid_slot(stream, store, payload, fingerprint, key, entry):
    slot, pos = struct.unpack_from("<i52xq", entry, 8)
    header = os.pread(stream.fileno(), 256, (slot + 1) * pitch(payload) - 256)
    return (
        len(header) == 256
        and sealed(header, b"RKVS")
        and struct.unpack_from("<HBxQ16s16s16xq", header, 4)
        == (1, store, payload, fingerprint, key, pos)
    )


def saved_prefix(key, journal, index, pools, sizes, fp, block_size):
    # Walk backwards to depth zero. The first intact checkpoint on this
    # branch counts only if every earlier block is also present.
    blocks, checkpoints = index
    depth = None
    saved = 0
    at_tip = True
    full = False
    while key != bytes(16):
        if key not in blocks:
            return None, False
        record = journal_record(journal, blocks[key])
        count, parent, position = struct.unpack_from("<H40x16sq", record, 6)
        if (
            count != block_size
            or position < 0
            or (depth is not None and position != depth)
        ):
            return None, False
        if not saved and key in checkpoints:
            checkpoint = journal_record(journal, checkpoints[key])
            tokens = struct.unpack_from("<q", checkpoint, 64)[0]
            if tokens == (position + 1) * block_size and all(
                valid_slot(pools[n], n, sizes[n], fp, key, entry)
                for n, entry in enumerate((record, checkpoint))
            ):
                saved = tokens
                full = at_tip
        key, depth, at_tip = parent, position - 1, False
    return (saved, full) if depth == -1 else (None, False)


def check_tips(keys, *args):
    for i, key in enumerate(keys):
        saved, full = saved_prefix(key, *args)
        if saved:
            if i == 0 and full:
                return (
                    "Compatible",
                    "Latest labelled checkpoint has a contiguous disk prefix",
                    saved,
                )
            return (
                "Partial",
                "An earlier checkpoint has a contiguous disk prefix",
                saved,
            )
    return (
        "Incomplete",
        "No intact labelled checkpoint chain. Shared prefixes may still match",
        0 if keys else None,
    )


def label_usage(keys, journal, index, sizes):
    """Count distinct, still-addressable slots even on broken or older branches."""
    if not keys:
        return None
    seen = set()
    counts = [0, 0]
    for tip in keys:
        key = tip
        while key != bytes(16) and key not in seen:
            seen.add(key)
            parent = bytes(16)
            for n, offsets in enumerate(index):
                if key not in offsets:
                    continue
                record = journal_record(journal, offsets[key])
                # The journal owns slot allocation. A damaged payload still
                # occupies its slot until eviction, replacement or reset.
                counts[n] += 1
                # Only the block journal carries the parent link. A surviving
                # checkpoint still occupies its own slot if its block was evicted.
                if n == 0:
                    parent = record[48:64]
            key = parent
    return {
        "blocks": counts[0],
        "block_bytes": counts[0] * pitch(sizes[0]),
        "checkpoints": counts[1],
        "checkpoint_bytes": counts[1] * pitch(sizes[1]),
    }


def check_labels(root, labels, tier, expected):
    def all_labels(status, reason):
        return dict.fromkeys(labels, (status, reason))

    if not expected:
        return all_labels("Unknown", "No qualified fingerprint for the deployed worker")
    if tier["sha256"] != expected:
        return all_labels(
            "Incompatible", "Store fingerprint differs from the deployed worker"
        )
    if not labels:
        return {}
    try:
        tips = {label: session_tips(root / ("coherence-" + label)) for label in labels}
        block_size = int(re.search(r"\bblock=(\d+)", tier["fields"]["entry"])[1])
        sizes = [
            int(re.search(r"\bpayload=(\d+)", tier["fields"][name])[1])
            for name in ("entry", "snapshot")
        ]
        fp = bytes.fromhex(expected)[:16]
        with (
            regular(root / "journal.bin") as journal,
            regular(root / "blocks.bin") as blocks,
            regular(root / "ckpts.bin") as checkpoints,
        ):
            before = os.fstat(journal.fileno())
            pools = (blocks, checkpoints)
            capacities = [
                os.fstat(pool.fileno()).st_size // pitch(size)
                for pool, size in zip(pools, sizes, strict=True)
            ]
            index = replay(journal, capacities)
            checks = {}
            for label, keys in tips.items():
                check = check_tips(keys, journal, index, pools, sizes, fp, block_size)
                usage = label_usage(keys, journal, index, sizes)
                checks[label] = (*check, usage)
            if any(
                session_tips(root / ("coherence-" + label)) != keys
                for label, keys in tips.items()
            ):
                return all_labels("Unknown", "Session labels changed during inspection")
            after = (root / "journal.bin").lstat()
            if (before.st_ino, before.st_mtime_ns, before.st_size) != (
                after.st_ino,
                after.st_mtime_ns,
                after.st_size,
            ):
                return all_labels("Unknown", "Journal changed during inspection")
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return all_labels("Unknown", "Unable to verify journal or checkpoint metadata")
    return checks


def read_tier(path):
    # Match TierFingerprint::canonical in the native worker, preserving field order.
    with regular(path) as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        return False
    try:
        tier = json.loads(raw)
    except (ValueError, RecursionError):
        return False
    if not isinstance(tier, dict) or tier.get("format") != "RKVJ1":
        return False
    fields = tier.get("fields")
    if (
        not isinstance(fields, dict)
        or not fields
        or not all(isinstance(v, str) for v in fields.values())
    ):
        return False
    canonical = "format=RKVJ1\n" + "".join(
        f"{key}={value}\n" for key, value in fields.items()
    )
    return (
        tier
        if hashlib.sha256(canonical.encode()).hexdigest() == tier.get("sha256")
        else None
    )


CHAT_DB = "chat-store.sqlite"


def chat_database(root, *, writable=False):
    path = root / CHAT_DB
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or path.resolve() != path.absolute()
    ):
        raise ValueError("Unsafe chat database")
    return sqlite3.connect(
        path.absolute().as_uri() + ("?mode=rw" if writable else "?mode=ro"),
        uri=True,
        timeout=3,
    )


def chat_config(db, root):
    tier = read_tier(root / "tier.json")
    config = db.execute("SELECT abi,version,budget FROM config WHERE id=1").fetchone()
    if not tier or not config or config[:2] != (tier["sha256"], 1):
        raise ValueError("Mismatched chat store ABI or version")
    return (
        config[0],
        config[2],
        int(re.search(r"\bblock=(\d+)", tier["fields"]["entry"])[1]),
    )


def chat_heads(db, block_size):
    for label, tip, tokens, stamp, pages, ckpts in db.execute(
        "SELECT label,tip,tokens,updated_ns,blocks,checkpoints FROM heads"
    ):
        if (
            not LABEL.fullmatch(label)
            or len(tip) != 16
            or not ckpts
            or len(pages) % 4
            or len(ckpts) % 4
            or tokens <= 0
            or tokens != len(pages) // 4 * block_size
        ):
            raise ValueError("Malformed chat manifest")
        yield (
            label[10:],
            tip,
            tokens,
            stamp,
            (memoryview(pages).cast("i"), memoryview(ckpts).cast("i")),
        )


def chat_traffic(db):
    """Take the counters in the same read transaction as the snapshot heads."""
    if not db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='traffic'"
    ).fetchone():
        return {}
    counters = {}
    total = {
        "scope": "encoded_snapshot_payload",
        "read_file_bytes": 0,
        "written_file_bytes": 0,
        "since": None,
    }
    for label, reads, writes, since in db.execute(
        "SELECT label,read_bytes,written_bytes,datetime(since,'unixepoch') FROM traffic"
    ):
        if (
            not isinstance(label, str)
            or (label and not LABEL.fullmatch(label))
            or any(type(n) is not int or n < 0 for n in (reads, writes))
            or not since
        ):
            raise ValueError("Invalid snapshot traffic row")
        total["read_file_bytes"] += reads
        total["written_file_bytes"] += writes
        stamp = since.replace(" ", "T") + "Z"
        total["since"] = min(total["since"] or stamp, stamp)
        if label:
            counters[label[10:]] = {"read_bytes": reads, "written_bytes": writes}
        else:
            total.update(
                unattributed_read_bytes=reads, unattributed_written_bytes=writes
            )
    total["tracked_chats"] = len(counters)
    return {"traffic": total, "chat_traffic": counters}


def inspect_chats(root, expected):
    labels, checks, usage, saved = {}, {}, {}, {}
    with contextlib.closing(chat_database(root)) as db:
        db.execute("BEGIN")
        abi, budget, block_size = chat_config(db, root)
        manifests = list(chat_heads(db, block_size))
        sizes = [{}, {}]
        for s, slot, size in db.execute("SELECT store,slot,size FROM objects"):
            sizes[s][slot] = size
        owners = [Counter(), Counter()]
        for _, _, _, _, groups in manifests:
            for s, slots in enumerate(groups):
                owners[s].update(slots)
        for key, tip, count, stamp, groups in manifests:
            labels[key] = stamp / 1e9
            numbers = [
                sum(sizes[s].get(i, 0) for i in slots) for s, slots in enumerate(groups)
            ]
            shared = sum(
                sizes[s].get(i, 0)
                for s, slots in enumerate(groups)
                for i in slots
                if owners[s][i] > 1
            )
            manifest_size = 74 + 16 + 16 + sum(g.nbytes for g in groups)
            usage[key] = {
                "blocks": len(groups[0]),
                "checkpoints": len(groups[1]),
                "block_bytes": numbers[0],
                "checkpoint_bytes": numbers[1],
                "label_bytes": manifest_size,
                "shared_bytes": shared,
                "exclusive_bytes": sum(numbers) + manifest_size - shared,
            }
            if not expected:
                checks[key] = ("Unknown", "Worker fingerprint is unqualified")
            elif expected != abi:
                checks[key] = ("Incompatible", "Snapshot ABI differs from worker")
            elif any(
                i not in sizes[s] for s, slots in enumerate(groups) for i in slots
            ) or any(
                not db.execute(
                    "SELECT 1 FROM objects WHERE store=? AND slot=? AND k=?",
                    (s, slots[0], tip),
                ).fetchone()
                for s, slots in enumerate(groups)
            ):
                checks[key] = ("Incomplete", "Missing published snapshot object")
            else:
                checks[key] = (
                    "Compatible",
                    "Committed chat manifest with a complete disk prefix",
                )
                saved[key] = count
        orphan = sum(
            size
            for s in (0, 1)
            for slot, size in sizes[s].items()
            if slot not in owners[s]
        )
        traffic = chat_traffic(db)
        free = db.execute("PRAGMA freelist_count").fetchone()[0] * 4096
    files = {}
    for name in (CHAT_DB, CHAT_DB + "-wal", CHAT_DB + "-shm", "tier.json", "LOCK"):
        try:
            st = (root / name).lstat()
        except FileNotFoundError:
            continue
        files[name] = {"bytes": st.st_size, "allocated": st.st_blocks * 512}
    issues = []
    fs = os.statvfs(root)
    available = fs.f_bavail * fs.f_frsize
    if available < 25 << 30:
        issues.append("Snapshot volume low on space. Review unreferenced objects")
    if budget and files[CHAT_DB]["bytes"] - free >= budget * 0.95:
        issues.append(
            "Chat snapshot budget nearly full. Review unreferenced objects or increase the budget"
        )
    return {
        **traffic,
        "storage": "chat-store-v1",
        "labels": labels,
        "checks": checks,
        "saved_tokens": saved,
        "label_usage": usage,
        "expected_fingerprint": expected,
        "fingerprint": abi,
        "budget_bytes": budget or None,
        "available_bytes": available,
        "path": str(root),
        "files": files,
        "issues": issues,
        "unreferenced_bytes": orphan,
        "allocated_bytes": sum(f["allocated"] for f in files.values()),
    }


def inspect_store(root, expected=None):
    if (root / CHAT_DB).exists():
        try:
            return inspect_chats(root, expected)
        except sqlite3.Error as exc:
            raise ValueError(f"Cannot inspect chat store: {exc}") from exc
    files, labels, label_sizes = {}, {}, {}
    for path in root.iterdir():
        match = LABEL.fullmatch(path.name)
        if not match and path.name not in POOL_FILES:
            continue
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue  # A label can disappear during eviction.
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Unexpected snapshot entry: {path.name}")
        if match:
            # Label files contain journal references, not token counts.
            labels[match[1]] = info.st_mtime
            label_sizes[match[1]] = info.st_size
        else:
            files[path.name] = {
                "bytes": info.st_size,
                "allocated": info.st_blocks * 512,
            }
    issues = []
    for name in sorted(POOL_FILES):
        if name not in files:
            issues.append(f"Missing {name}")
        elif name != "LOCK" and not files[name]["bytes"]:
            issues.append(f"Empty {name}")
    tier = None
    if files.get("tier.json", {}).get("bytes"):
        tier = read_tier(root / "tier.json")
        if not tier:
            issues.append("Invalid tier.json fingerprint")
    if issues:
        checks = dict.fromkeys(
            labels, ("Incomplete", "Snapshot pool metadata missing or invalid")
        )
    else:
        checks = check_labels(root, labels, tier, expected)
    return {
        "checks": {key: check[:2] for key, check in checks.items()},
        "saved_tokens": {
            key: check[2] for key, check in checks.items() if len(check) > 2
        },
        "label_usage": {
            key: {**check[3], "label_bytes": label_sizes[key]}
            for key, check in checks.items()
            if len(check) > 3 and check[3] is not None
        },
        "expected_fingerprint": expected,
        "fingerprint": tier["sha256"] if tier else None,
        "issues": issues,
        "path": str(root),
        "files": files,
        "allocated_bytes": sum(f["allocated"] for f in files.values()),
        "labels": labels,
    }


def file_stamp(path):
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("Unsafe snapshot entry")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def native_revision(model, identity, root):
    if (root / CHAT_DB).exists():
        try:
            with contextlib.closing(chat_database(root)) as db:
                db.execute("BEGIN")
                abi, budget, _ = chat_config(db, root)
                if not identity or QUALIFIED.get(identity) != abi:
                    raise ValueError("Unqualified snapshot deployment")
                heads = sorted(
                    db.execute("SELECT label,hex(tip),tokens,updated_ns FROM heads")
                )
                return {
                    "revision": digest(
                        [
                            model,
                            identity,
                            str(root),
                            budget,
                            heads,
                            file_stamp(root / CHAT_DB),
                            file_stamp(root / (CHAT_DB + "-wal"))
                            if (root / (CHAT_DB + "-wal")).exists()
                            else None,
                        ]
                    ),
                    "labels": {label[10:]: stamp / 1e9 for label, _, _, stamp in heads},
                }
        except sqlite3.Error as exc:
            raise ValueError("Chat revision unavailable") from exc
    # The worker writes fixed-size pools in place. Checking just journal length,
    # directory times or label names misses replacements and evictions.
    files = {name: file_stamp(root / name) for name in POOL_FILES - {"LOCK"}}
    tier = read_tier(root / "tier.json")
    if not identity or not tier or QUALIFIED.get(identity) != tier["sha256"]:
        raise ValueError("Unqualified snapshot deployment")
    labels = {}
    for path in root.iterdir():
        if match := LABEL.fullmatch(path.name):
            labels[match[1]] = [file_stamp(path), [k.hex() for k in session_tips(path)]]
    if any(file_stamp(root / name) != stamp for name, stamp in files.items()):
        raise ValueError("Native snapshot changed during inspection")
    files["LOCK"] = file_stamp(root / "LOCK")
    return {
        "revision": digest([model, identity, str(root), files, labels]),
        "labels": {k: v[0][3] / 1e9 for k, v in labels.items()},
    }


def legacy_revision(root, contract, model):
    if Path(contract["cache_root"]) != root:
        raise ValueError("Unexpected legacy cache root")
    snapshots = root.parents[1] / "snapshots" / "qwen3.8"
    files, chats, members = {}, {}, {}

    def walk(directory):
        if not stat.S_ISDIR(directory.lstat().st_mode):
            raise ValueError("Unsafe snapshot directory")
        for path in directory.iterdir():
            if stat.S_ISDIR(path.lstat().st_mode):
                walk(path)
                continue
            stamp = file_stamp(path)
            checksum = None
            if path.name == "chat.json" or path.suffix == ".qkv":
                with regular(path) as stream:
                    raw = stream.read(1048577 if path.name == "chat.json" else 48)
                if len(raw) > 1048576:
                    raise ValueError("Oversized manifest")
                checksum = hashlib.sha256(raw).hexdigest()
                if path.name == "chat.json":
                    chat = json.loads(raw)
                    if (
                        chat.get("status") != "purged"
                        and chat.get("id") == path.parent.name
                    ):
                        chats[path.parent.name] = chat["generation"]
            files[str(path)] = (stamp, checksum)
            parts = path.relative_to(snapshots).parts
            if (
                len(parts) >= 5
                and parts[1:3] == ("data", "qwen-chat-cache-v1")
                and (path.name == "chat.json" or path.suffix == ".qkv")
            ):
                members.setdefault(parts[3], {})[str(path)] = (stamp, checksum)

    walk(snapshots)
    ledger = root / "snapshot-retirements.json"
    files[str(ledger)] = file_stamp(ledger) if ledger.exists() else None
    usage = os.statvfs(snapshots)
    return {
        "available_bytes": usage.f_bavail * usage.f_frsize,
        "revision": digest([contract, model, files]),
        "generations": chats,
        "chat_revisions": {
            key: digest([contract["data_abi"], contract["runtime_abi"], parts])
            for key, parts in members.items()
        },
    }
