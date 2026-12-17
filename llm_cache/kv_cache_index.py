"""Private, replaceable desktop indexes. Never persist messages or credentials."""

import hashlib
import json
import os
import re
import stat
import tempfile
import time
from pathlib import Path

from qwen_r9700_lab import kv_cache_store as store

VERSION = 2
LIMIT = 16 * 1024 * 1024


def directory():
    root = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "aimgr" / "kv"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise ValueError("Unsafe cache index directory")
    return root


def read(key):
    try:
        with store.regular(directory() / (key + ".json")) as stream:
            info = os.fstat(stream.fileno())
            if (
                info.st_uid != os.getuid()
                or info.st_mode & 0o077
                or info.st_size > LIMIT
            ):
                return {}
            record = json.loads(stream.read(LIMIT + 1))
        data = record["data"]
        if (
            record["version"] == VERSION
            and isinstance(data, dict)
            and record["sha256"] == store.digest(data)
        ):
            return data
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        pass
    return {}


def write(key, data):
    tmp = None
    try:
        root = directory()
        encoded = json.dumps(
            {"version": VERSION, "data": data, "sha256": store.digest(data)},
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
        if len(encoded) > LIMIT:
            return
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(encoded)
        tmp.replace(root / (key + ".json"))
    except (OSError, ValueError):
        pass  # Optional. A read-only home should still get an accurate inventory.
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def session_stamp(path):
    index = path.parent / ".identity.json"
    return store.digest(
        [
            str(path),
            store.file_stamp(path),
            store.file_stamp(index) if index.exists() else None,
        ]
    )


def sessions(read_session):
    saved = read("sessions")
    updated = {}

    def lookup(path):
        stamp = session_stamp(path)
        row = saved.get(stamp)
        if not row or "has_messages" not in row:
            row = read_session(path)
            if stamp != session_stamp(path):
                raise ValueError("Session changed during inspection")
        if row:
            # Only the parsed summary, never transcript entries.
            updated[stamp] = dict(
                row, models=sorted(row["models"]), session_stamp=stamp
            )
            return updated[stamp]

    return lookup, updated, saved


def project_stamp(cwd):
    if not cwd or not Path(cwd).is_absolute():
        return None
    root = Path(cwd)
    paths = [
        Path.home() / ".pi/agent" / name
        for name in ("settings.json", "AGENTS.md", "SYSTEM.md", "APPEND_SYSTEM.md")
    ]
    for folder in (root, *root.parents):
        paths.extend(
            folder / name
            for name in (
                "AGENTS.md",
                "CLAUDE.md",
                ".pi/settings.json",
                ".pi/SYSTEM.md",
                ".pi/APPEND_SYSTEM.md",
            )
        )
    try:
        values = [
            (str(p), store.file_stamp(p.resolve()) if p.is_file() else None)
            for p in paths
        ]
        return store.digest(values), max((st[-1] for _, st in values if st), default=0)
    except (OSError, ValueError):
        return None


def cached(host, model, revision):
    if not revision:
        return
    record = read(host + "-" + model)
    info = record.get("info")
    if (
        record.get("revision") == revision
        and isinstance(info, dict)
        and (model != "qwen4" or "label_usage" in info)
        and (model != "qwen3.8" or "read_file_bytes" in info.get("traffic", {}))
        and 0 <= time.time() - record.get("time", 0) < 86400
    ):
        return {**info, "index_hit": True}


def remember(host, model, revision, info):
    if (
        not revision
        or info.get("issues")
        or any(c[0] == "Unknown" for c in info.get("checks", {}).values())
        or any(r.get("state") == "busy" for r in info.get("chats", []))
    ):
        return
    # Never replay transient memory/transfer state.
    if model == "qwen3.8":
        rows = [{**row, "handover": None, "tail": None} for row in info["chats"]]
        info = {**info, "chats": rows}
    info = {key: value for key, value in info.items() if key != "drive"}
    write(host + "-" + model, {"revision": revision, "time": time.time(), "info": info})


def transcript_stamp(path):
    st = path.stat()
    raw = f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_ctime_ns}"
    return hashlib.sha256(raw.encode()).hexdigest()


def profile_files(record):
    """Record local dependency stamps so a closed Pi need not be started to check them."""
    config = (
        Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config")
        / "qwen-r9700/pi-radiance/client.json"
    )
    deployment = json.loads(config.read_bytes())
    install = Path(deployment["runtimeRoot"]) / "install"
    profile = install / "desktop/current/profile.json"
    paths = {
        config,
        profile,
        Path(record["latest"]["manifest_path"]),
        Path(record["entry_point"]),
    }
    if deployment.get("operatingPrompt"):
        paths.add(Path(deployment["operatingPrompt"]))
    # Track the installed extension roots and their literal local imports.
    pending = list(map(Path, record["running"]["extensions"]))
    while pending:
        path = pending.pop().resolve(strict=True)
        if path in paths:
            continue
        paths.add(path)
        if len(paths) > 1024 or path.stat().st_size > 4 * 1024 * 1024:
            raise ValueError("Unbounded extension inventory")
        for dep in re.findall(
            r"""(?:from\s*|import\s*(?:\(\s*)?)["'](\.[^"']+\.[cm]?[jt]s)["']""",
            path.read_text(),
        ):
            child = path.parent / dep
            if child.is_file():
                pending.append(child)
    return sorted(map(str, paths))


def files_stamp(paths):
    return store.digest(
        [(name, store.file_stamp(Path(name).resolve(strict=True))) for name in paths]
    )


def client_stamp():
    runtime = Path(os.getenv("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    try:
        builds = {}
        current = set()
        for path in (runtime / "pi/processes").glob("*.json"):
            with store.regular(path) as handle:
                record = json.loads(handle.read(262144))
            pid = record["pid"]
            if not (Path("/proc") / str(pid)).is_dir():
                continue
            latest = record["latest"]
            if latest["status"] == "current":
                current.add(pid)
                builds[
                    store.digest(
                        [latest["sdk_fingerprint"], latest["extensions_fingerprint"]]
                    )
                ] = record
        saved = read("profile")
        if len(builds) == 1:
            identity, record = next(iter(builds.items()))
            if saved.get("identity") != identity:
                paths = profile_files(record)
                saved = {
                    "identity": identity,
                    "paths": paths,
                    "stamp": files_stamp(paths),
                }
                write("profile", saved)
        if (
            len(builds) > 1
            or not saved
            or files_stamp(saved["paths"]) != saved["stamp"]
        ):
            return None, set()
        return saved["identity"], current
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return None, set()


def preview_receipt(session, model):
    key = hashlib.sha256((model + ":" + session["session_hash"]).encode()).hexdigest()
    with store.regular(directory() / ("preview-" + key + ".json")) as stream:
        st = os.fstat(stream.fileno())
        if st.st_mode & 0o077 or st.st_uid != os.getuid() or st.st_size > 4096:
            raise ValueError("Invalid preview receipt")
        return json.loads(stream.read(4097)), st.st_mtime_ns


def consistent_receipt(session, model, proof):
    # Pi can observe a different prompt while the dashboard is closed, even
    # when the transcript and worker storage have not changed.
    try:
        item, _ = preview_receipt(session, model)
        context = min(item["context"], item["total"])
        return (
            item["session"] == session["session_hash"]
            and item["model"] == model
            and item["transcript"] == session["transcript"]
            and store.digest(item["projection"]) == proof["projection"]
            and context == proof["context"]
            and min(context, item["disk"]) == proof["disk"]
        )
    except FileNotFoundError:
        return True  # Live previews can be observed before Pi writes a receipt.
    except (OSError, TypeError, KeyError, ValueError):
        return False


def closed_measurement(session, model, revision):
    """Accept a Pi-written measurement only while its original worker view survives."""
    if (
        revision is None
        or not session.get("client_stamp")
        or session.get("active_processes")
        or session.get("partial")
        or session.get("ambiguous")
    ):
        return
    try:
        item, modified = preview_receipt(session, model)
        if (
            item["revision"] == revision
            and item["model"] == model
            and item["session"] == session["session_hash"]
            and item["transcript"] == session["transcript"]
            and store.digest([item["sdk"], item["extensions"]])
            == session["client_stamp"]
            and modified >= session["project_changed_ns"]
            and all(
                type(item[k]) is int for k in ("disk", "total", "context", "matched")
            )
            and 0 <= item["disk"] <= item["total"]
            and item["context"] > 0
            and 0 <= item["matched"] <= item["total"]
        ):
            return item
    except (OSError, TypeError, KeyError, ValueError):
        return


def evidence_key(model, session, info, chat):
    if (
        not info.get("store_revision")
        or not session.get("session_stamp")
        or not session.get("project_stamp")
        or not session.get("client_stamp")
        or session.get("ambiguous")
        or session.get("partial")
    ):
        return None
    return store.digest(
        [
            model,
            info.get("chat_revisions", {}).get(chat, info["store_revision"]),
            session["session_stamp"],
            session["local_generation"],
            session["project_stamp"],
            session["client_stamp"],
        ]
    )


def evidence(row, session, model, info, item):
    """Persist only authenticated measurements, never guesses from snapshot length."""
    key = evidence_key(model, session, info, row["id"])
    if not key:
        return None
    name = "match-" + store.digest([model, row["id"]])
    proof = session.get("proof", {})
    if item:
        projection = item.get("projection")
        if (
            not isinstance(projection, dict)
            or not all(
                isinstance(projection.get(k), str) and len(projection[k]) == 64
                for k in ("request", "branch", "tools", "instructions")
            )
            or session.get("transcript") != item.get("transcript")
            or not (session.get("current_build") or not session.get("active_processes"))
            or not item.get("context")
            or not session.get("transcript")
        ):
            return None
        entry = {
            "key": key,
            "projection": store.digest(projection),
            "disk": row["disk_tokens"],
            "context": row["context_tokens"],
        }
        if entry != proof:
            write(name, entry)
            session["proof"] = entry
        return None
    if (
        not session.get("active_processes")
        and proof.get("key") == key
        and type(proof.get("context")) is int
        and type(proof.get("disk")) is int
        and 0 <= proof["disk"] <= proof["context"]
        and proof["context"] > 0
        and consistent_receipt(session, info.get("model"), proof)
    ):
        return proof
    return None
