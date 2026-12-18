"""Live Qwen4 label cleanup and offline Qwen3.8 snapshot maintenance. Also executed on the AI host."""

import fcntl
import http.client
import json
import os
import re
import secrets
import stat
import subprocess
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path

from . import kv_cache_store as native
from . import radiance_cache as cache


@contextmanager
def lease(path, *, create=False):
    flags = (
        os.O_NOFOLLOW
        | os.O_NONBLOCK
        | (os.O_CREAT | os.O_RDWR if create else os.O_RDONLY)
    )
    with os.fdopen(os.open(path, flags, 0o600), "rb") as handle:
        st = os.fstat(handle.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise ValueError("Unsafe maintenance lock")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def category(info):
    """Recognise fixture identities narrowly. A user-assigned title is insufficient."""
    title, cwd, session = (info.get(k) for k in ("title", "cwd", "session_file"))
    if not all(isinstance(s, str) for s in (title, cwd, session)):
        return None
    if not session:
        if not cwd and title == "Synthetic XML round benchmark":
            return "synthetic"
        if cwd in {"/qualification", "/workspace/qualification"} and (
            title in cache.TEST_CHAT_TITLES
            or title == "Synthetic context capacity checkpoint"
            or re.fullmatch(
                r"Synthetic context capacity release smoke release\.[a-zA-Z0-9]{8}( other chat)?",
                title,
            )
        ):
            return "synthetic"
    base = str(Path.home() / ".local/state/qwen-r9700/diagnostics")
    if (
        title == cwd
        and re.fullmatch(
            re.escape(base) + r"/pi-model-switch\.[a-zA-Z0-9]{6}/project", cwd
        )
        and Path(session).parent == Path(cwd) / ".pi/sessions"
        and re.fullmatch(r"[0-9TZ:-]+_[0-9a-f-]{36}\.jsonl", Path(session).name)
    ):
        return "diagnostics"
    return None


def pool_stamp(root):
    return {name: native.file_stamp(root / name) for name in native.POOL_FILES}


def restore_label(staged, path):
    # link is an atomic create-if-absent. A newer worker publication always wins.
    try:
        os.link(staged, path, follow_symlinks=False)
    except FileExistsError:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError("Unexpected Qwen4 label during recovery") from None
    staged.unlink()
    cache.sync_directory(path.parent)


def retire_label(host, path, stamp, pool, model, view):
    # Radiance publishes by renaming a complete file. An lstat followed by
    # unlink on the public name could delete a fresh publication in between.
    staged = path.with_name(".aimgr-clean-" + path.name)
    with native.regular(path) as original:
        if native.file_stamp(path) != stamp or pool_stamp(path.parent) != pool:
            return "Qwen4 storage changed"
        path.rename(staged)
        try:
            current = staged.lstat()
            # Moving the file changes ctime. Hold the inspected inode open
            # across the rename to prevent inode reuse during comparison.
            if (
                not os.path.samestat(os.fstat(original.fileno()), current)
                or native.file_stamp(staged)[:-1] != stamp[:-1]
                or current.st_nlink != 1
            ):
                return "Qwen4 replaced the label"
            if view is not None and host.live_view(model) != view:
                return "Qwen4 sessions changed"
            if pool_stamp(path.parent) != pool:
                return "Qwen4 storage changed"
            staged.unlink()
        finally:
            if os.path.lexists(staged):
                restore_label(staged, path)
        cache.sync_directory(path.parent)
    return None


def clean_native(host, protected, apply, result):
    model, identity, root = host.deployment()
    expected = native.QUALIFIED.get(identity)
    if not expected or root.resolve(strict=True) != root:
        raise ValueError("Unqualified Qwen4 deployment or unsafe snapshot root")
    if (root / native.CHAT_DB).exists():
        # Only an explicit full chat ID may retire a persistent manifest.
        return
    # Serialise cleaners on the directory, independently of the engine's LOCK.
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with lease(root / "LOCK") as offline:
            clean_labels(host, root, model, expected, offline, protected, apply, result)
    finally:
        os.close(fd)


def clean_labels(host, root, model, expected, offline, protected, apply, result):
    view = None if offline else host.live_view(model)
    # Recover any label interrupted between the rename and the final check.
    for staged in root.glob(".aimgr-clean-coherence-*"):
        name = staged.name.removeprefix(".aimgr-clean-")
        if native.LABEL.fullmatch(name):
            if not apply:
                raise ValueError(
                    "Interrupted label cleanup. Run clean --category orphaned --apply to recover"
                )
            if not native.session_tips(staged):
                raise ValueError("Invalid staged label")
            restore_label(staged, root / name)
    pool = pool_stamp(root)
    stamps = {
        path.name: native.file_stamp(path)
        for path in root.iterdir()
        if native.LABEL.fullmatch(path.name)
    }
    report = native.inspect_store(root, expected)
    if (
        report["issues"]
        or report["fingerprint"] != expected
        or pool_stamp(root) != pool
    ):
        raise ValueError("Cannot verify stable Qwen4 pool metadata")
    if view is not None and host.live_view(model) != view:
        raise ValueError("Qwen4 sessions changed during inspection")
    for key, (status, reason) in report["checks"].items():
        name = "coherence-" + key
        if key in protected or (view is not None and name in view[1]):
            continue
        if status == "Unknown":
            raise ValueError(reason)
        if status != "Incomplete" or report["saved_tokens"].get(key) != 0:
            continue
        path = root / name
        stamp = stamps.get(name)
        if (
            not stamp
            or native.file_stamp(path) != stamp
            or path.lstat().st_nlink != 1
            or not native.session_tips(path)
        ):
            raise ValueError("Qwen4 label changed or unsafe")
        row = {
            "category": "orphaned",
            "model": "qwen4",
            "id": key,
            "file_bytes": stamp[2],
        }
        if apply:
            reason = retire_label(host, path, stamp, pool, model, view)
            if reason:
                row["blocked"] = reason
        result.append(row)


def retire(store, info, ledger, ledger_path, entry, pending):
    """Reuse the engine's durable generation retirement and garbage collection."""
    key = entry["abi"] + "/" + entry["chat_id"]
    prior = ledger["entries"].get(key, {})
    try:
        io = cache._maintenance_json(store.directory / "io.json")
    except FileNotFoundError:
        io = {"available": False}
    ledger["entries"][key] = record = {
        **entry,
        "reason": "purged_test",
        "status": "pending",
        "retired_at": datetime.now(UTC).isoformat(),
        "io": cache._merge_io_history(prior.get("io", {}), io),
    }
    cache.atomic_write(ledger_path, json.dumps(ledger, sort_keys=True).encode())
    if info.get("status") != "purged":
        retired = set(info.get("retired_generations", [])) | {info["generation"]}
        retired.update(p.name for p in store.generations.iterdir())
        marker = {
            **cache.identity(info),
            "format": cache.FORMAT,
            "generation": secrets.token_hex(32),
            "status": "purged",
            "tokens": 0,
            "head": [],
            "retired_generations": sorted(retired),
            "purged_at": record["retired_at"],
        }
        store = cache.ChatStore(store.root, marker, create=False)
        store.generation.mkdir(mode=0o700)
        cache.sync_directory(store.generations)
        info = marker
    store._collect(info)
    for path in pending:
        path.unlink()
    cache.sync_directory(store.directory)
    record["status"] = "complete"
    cache.atomic_write(ledger_path, json.dumps(ledger, sort_keys=True).encode())


def clean_test(data, directory, info, kind, ledger, ledger_path, idle, apply):
    key = directory.name
    store = cache.ChatStore(data, info, create=False)
    row = {"category": kind, "model": "qwen3.8", "id": key, "title": info["title"]}
    try:
        with store.lock(exclusive=True, preview=True):
            if store.metadata(preview=True) != info:
                raise ValueError("Snapshot changed during inspection")
            files = cache._owned_test_files(directory)
            pending = [
                p
                for p in files
                if p.parent == directory and p.name.startswith(".pending-")
            ]
            payloads = [p for p in files if p.parent != directory] + pending
            previous = ledger["entries"].get(f"{data.parent.name}/{key}", {})
            if (
                info.get("status") == "purged"
                and not payloads
                and previous.get("status") == "complete"
            ):
                return None
            row["file_bytes"] = sum(p.stat().st_size for p in payloads)
            if not idle:
                row["blocked"] = "Qwen3.8 holds the engine lock"
            elif apply:
                entry = {
                    "abi": data.parent.name,
                    "chat_id": key,
                    "title": info["title"],
                    "tokens": info.get("tokens", 0),
                    "files": len(payloads),
                    "file_bytes": row["file_bytes"],
                }
                retire(store, info, ledger, ledger_path, entry, pending)
    except BlockingIOError:
        row["blocked"] = "Snapshot busy"
    return row


def clean_legacy(root, categories, protected, apply, result):
    snapshots = cache.snapshot_directory(root)
    if root.resolve(strict=True) != root or snapshots.resolve(strict=True) != snapshots:
        raise ValueError("Unsafe Qwen3.8 cache path")
    lock = root / ".snapshot-retirement.lock"
    with lease(lock, create=True) if apply else nullcontext(True) as available:
        if not available:
            raise ValueError("Qwen3.8 maintenance in progress")
        ledger_path = root / "snapshot-retirements.json"
        ledger = cache._retirement_ledger(ledger_path)
        for namespace in sorted(snapshots.iterdir()):
            if not cache.ID.fullmatch(namespace.name) or namespace.is_symlink():
                continue
            data = namespace / "data"
            if data.is_symlink() or not data.is_dir():
                continue  # Runtime aliases share a physical data namespace.
            managed = data / cache.FORMAT
            if not managed.exists():
                continue
            cache.real_directory(managed)
            with lease(managed / ".engine.lock") as idle:
                for directory in sorted(managed.iterdir()):
                    key = directory.name
                    if not cache.ID.fullmatch(key) or key in protected:
                        continue
                    cache.real_directory(directory)
                    manifest = directory / "chat.json"
                    if not manifest.exists():
                        continue
                    info = cache._maintenance_json(manifest)
                    kind = category(info)
                    if kind not in categories:
                        continue
                    if info.get("id") != key:
                        raise ValueError("Snapshot identity mismatch")
                    row = clean_test(
                        data, directory, info, kind, ledger, ledger_path, idle, apply
                    )
                    if row:
                        result.append(row)


def run(categories, protected, apply, *, host):
    rows, errors = [], []
    actions = []
    if "orphaned" in categories:
        actions.append(("qwen4", clean_native, (host, protected["qwen4"],)))
    if {"synthetic", "diagnostics"}.intersection(categories):
        actions.append(
            (
                "qwen3.8",
                clean_legacy,
                (Path(cache.DEFAULT_ROOT), categories, protected["qwen3.8"]),
            )
        )
    for model, action, args in actions:
        try:
            action(*args, apply, rows)
        except (
            OSError,
            KeyError,
            ValueError,
            TypeError,
            subprocess.SubprocessError,
            http.client.HTTPException,
        ) as error:
            errors.append(f"{model} cleanup failed: {error}")
    return {"dry_run": not apply, "entries": rows, "errors": errors}
