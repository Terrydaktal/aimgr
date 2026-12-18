"""Desktop KV cache inventory for aimgr's native and vLLM chat workers."""

import argparse
import curses
import functools
import hashlib
import http.client
import inspect
import json
import os
import socket
import struct
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from qwen_r9700_lab import kv_cache_store as store

from . import kv_cache_index as index
from . import kv_cache_opsec as opsec
from . import radiance_cache_cli as legacy
from . import radiance_cache_live as live
from .usage import HELP, vllm_help

WORKERS = {"qwen4": "qwen4", "qwen3.8": "qwen38"}
ERRORS = (OSError, ValueError, subprocess.SubprocessError, http.client.HTTPException)


def session_header(path):
    with legacy.audit.open_regular(path) as stream:
        header = json.loads(stream.readline(65536))
    if isinstance(header, dict) and header.get("type") == "session":
        sid = header.get("id")
        if isinstance(sid, str) and sid:
            return hashlib.sha256(sid.encode()).hexdigest(), str(
                header.get("cwd") or ""
            )


@functools.lru_cache(maxsize=256)
def cached_session(path, stamp):
    # Reparse only when the transcript or migrated identity mapping changes.
    # Retain summary fields, never message text.
    return legacy.session_info(path, all_models=True)


def local_session(path):
    index = path.parent / ".identity.json"
    info = path.stat()
    stamp = (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_ctime_ns,
        index.lstat().st_ctime_ns if index.exists() else None,
    )
    return cached_session(path, stamp)


def worker_for(name):
    if name == legacy.MODEL:
        return "qwen3.8"
    if name and name.startswith("qwen4-"):
        return "qwen4"
    return None


def local_metadata(roots, data):
    reader, updated, previous = index.sessions(local_session)
    sessions, problems = legacy.discover_sessions(roots, read_session=reader)
    if updated != previous:
        index.write("sessions", updated)
    projects = {}
    client, current = index.client_stamp()
    processes, warnings = legacy.discover_active_processes(roots)
    if problems or warnings:
        data["errors"].append(
            f"{len(problems) + len(warnings)} local Pi lookup(s) failed"
        )
    local = {"qwen4": {}, "qwen3.8": {}}
    data["local"] = local
    data["local_transcript_bytes"] = 0
    for session in sessions:
        try:
            transcript = index.transcript_stamp(Path(session["session_file"]))
        except OSError:
            transcript = None
        cwd = session["cwd"]
        if cwd not in projects:
            projects[cwd] = index.project_stamp(cwd) or (None, 0)
        # The process marker always uses the path-aware identity, including on Qwen4.
        pid_rows = [proc for proc in processes if proc["chat_id"] == session["id"]]
        native_id = hashlib.sha256(session["session_id"].encode()).hexdigest()
        used = {worker_for(name) for name in session["models"]} - {None}
        if used:
            data["local_transcript_bytes"] += session["transcript_bytes"]
        for model, key in (("qwen3.8", session["id"]), ("qwen4", native_id)):
            local[model][key] = {
                "session_hash": native_id,
                "session_stamp": session.get("session_stamp"),
                "transcript": transcript,
                "client_stamp": client,
                "current_build": len(pid_rows) == 1 and pid_rows[0]["pid"] in current,
                "proof": index.read("match-" + store.digest([model, key]))
                if client
                else {},
                "project_stamp": projects[cwd][0],
                "project_changed_ns": projects[cwd][1],
                "partial": session["partial"],
                "ambiguous": key in local[model],
                "title": session["title"],
                "project": session["cwd"],
                "last_turn_tokens": session["last_turn_tokens"]
                if worker_for(session["last_turn_model"]) == model
                else None,
                "active_processes": pid_rows
                if worker_for(session["current_model"]) == model
                else [],
                "local_generation": session["generation"],
                "pending_messages": session["pending_messages"],
                "used": model in used and session.get("has_messages", True),
            }


def native_disk(host):
    if host == "local":
        return store.deployed_store()
    proc = subprocess.run(
        [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            "ai",
            "python3 -",
        ],
        input=Path(store.__file__).read_text(),
        capture_output=True,
        text=True,
        timeout=12,
        check=False,
    )
    if proc.returncode:
        raise ValueError(proc.stderr.strip() or "SSH inspection failed")
    return json.loads(proc.stdout)


def legacy_disk(host, *, audit=False):
    def codes(record):
        return [
            issue["code"]
            for issue in record["issues"]
            if not audit or issue["severity"] in ("warning", "error")
        ]

    # Use the same lock, generation and manifest checks as the detailed audit.
    report = legacy.collect(
        argparse.Namespace(
            host=host,
            no_sessions=True,
            sessions_root=[],
            cache_root=legacy.DEFAULT_ROOT,
            abi=None,
            verify=False,
            stale_after=300,
        )
    )
    rows = []
    owners = Counter()
    inodes = {}
    for chat in report["chats"]:
        objects = {
            tuple(obj["inode"]): obj
            for obj in chat.get("objects", [])
            if obj.get("inode")
        }
        owners.update(objects.keys())
        inodes.update(objects)
    for chat in report["chats"]:
        objects = {
            tuple(obj["inode"]): obj
            for obj in chat.get("objects", [])
            if obj.get("inode")
        }
        shared = sum(obj["file_bytes"] for i, obj in objects.items() if owners[i] > 1)
        total = (
            sum(obj["file_bytes"] for obj in objects.values())
            if objects
            else chat["totals"]["file_bytes"]
        )
        meta = chat["metadata"]
        state = meta.get("status", "unknown")
        if not chat["consistent"]:
            state = "busy"
        elif (
            chat["missing_blocks"]
            or chat["invalid_blocks"]
            or legacy.health(chat) == "ERROR"
        ):
            state = "incomplete"
        elif state == "ready" and legacy.health(chat) != "SAVED":
            state = "check"
        # An interrupted publication can leave the previous manifest intact.
        # Count only its published head, never the unflushed RAM tail.
        published = meta.get("tokens")
        intact = (
            chat["consistent"]
            and live.count(published)
            and chat["expected_blocks"]
            and chat["valid_blocks"] == chat["expected_blocks"]
            and not chat["missing_blocks"]
            and not chat["invalid_blocks"]
            and legacy.health(chat) != "ERROR"
        )
        rows.append(
            {
                "id": chat["id"],
                "abi": chat["abi"],
                "generation": meta.get("generation"),
                "project": meta.get("cwd") or meta.get("title"),
                "title": meta.get("title"),
                "published_tokens": meta.get("tokens"),
                "valid_blocks": chat["valid_blocks"],
                "expected_blocks": chat["expected_blocks"],
                "coverage_percent": chat["coverage_percent"],
                "disk_bytes": total,
                "shared_bytes": shared if objects or not total else None,
                "exclusive_bytes": total - shared if objects or not total else None,
                "read_bytes": chat["io"].get("read_file_bytes", 0)
                if chat.get("io", {}).get("available")
                else None,
                "written_bytes": chat["io"].get("written_file_bytes", 0)
                if chat.get("io", {}).get("available")
                else None,
                "handover": legacy.handover_residency(report, chat["id"])
                if report.get("scheduler", {}).get("active")
                else None,
                "tail": legacy.tail_residency(report, chat["id"])
                if report.get("tail_journal", {}).get("active")
                else None,
                "save_pending": bool(chat.get("pending_checkpoint")),
                "state": state,
                "disk_tokens": published if intact else None,
                "allocated_bytes": chat["totals"]["allocated_bytes"],
                "issues": codes(chat),
            }
        )
    return {
        "expected_abi": report.get("expected_abi"),
        "model": report.get("model", legacy.MODEL),
        "allocated_bytes": report["totals"]["allocated_bytes"]
        - sum((owners[i] - 1) * obj["allocated_bytes"] for i, obj in inodes.items()),
        "chats": rows,
        "issues": codes(report),
        "file_bytes": report["totals"]["file_bytes"],
        "traffic": report["io"].get("lifetime", report["io"]),
        "available_bytes": report["filesystem"]["available_bytes"],
        "storage": report["storage"],
        "drive": report["drive"],
    }


def project_roots():
    # Include grouped projects such as Dev/speech/diarise. Never walk an entire
    # source tree in the absence of a .pi/sessions directory.
    yield legacy.DEFAULT_SESSIONS
    yield Path.home() / ".pi/agent/sessions"
    for folder in ("tasks", "Dev", "repos"):
        root = Path.home() / folder
        for pattern in ("*/.pi/sessions", "*/*/.pi/sessions", "*/*/*/.pi/sessions"):
            for path in root.glob(pattern):
                if path.resolve() == path:
                    yield path


def revisions(host, models):
    if not models:
        return {}
    if host == "local":
        return store.revisions(models, legacy.DEFAULT_ROOT)
    try:
        result = subprocess.run(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=3",
                "ai",
                "python3",
                "-",
                "revisions",
                ",".join(models),
                legacy.DEFAULT_ROOT,
            ],
            input=Path(store.__file__).read_text(),
            text=True,
            timeout=5,
            capture_output=True,
            check=True,
        )
        return json.loads(result.stdout)
    except ERRORS:
        return {}  # Never use the index when change detection fails.


def drive_probe(host):
    """Refresh the shared NVMe counters even when neither snapshot tree changed."""
    if host == "local":
        return legacy.audit.drive_health(Path(legacy.DEFAULT_ROOT))
    script = "\n".join(
        (
            "import json, shutil, subprocess, time",
            "from pathlib import Path",
            inspect.getsource(legacy.audit.command_json),
            inspect.getsource(legacy.audit.drive_health),
            f"print(json.dumps(drive_health(Path({legacy.DEFAULT_ROOT!r}))))",
        )
    )
    try:
        result = subprocess.run(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=3",
                "ai",
                "python3 -",
            ],
            input=script,
            text=True,
            capture_output=True,
            timeout=6,
            check=True,
        )
        return json.loads(result.stdout)
    except ERRORS:
        return {"available": False}


def collect_disk(args, *, progress=None, **_):
    data = {"errors": [], "projects": {}}
    audit = getattr(args, "command", None) == "audit"
    data["audit"] = audit
    indexed = not audit and not args.no_sessions and hasattr(args, "inventory_interval")
    with ThreadPoolExecutor(max_workers=3) as pool:
        guest = None
        if (
            not audit
            and not args.no_sessions
            and not args.sessions_root
            and args.host == "ai"
        ):
            guest = pool.submit(opsec.discover)
        stamps = pool.submit(revisions, args.host, args.models) if indexed else None
        if not args.no_sessions:
            roots = [
                Path(p).expanduser().absolute()
                for p in (args.sessions_root or project_roots())
            ]
            if not audit:
                local_metadata(roots, data)
            elif "qwen4" in args.models:
                headers, problems = legacy.discover_sessions(
                    roots, read_session=session_header
                )
                data["projects"] = dict(headers)
                if problems:
                    data["errors"].append(
                        f"{len(problems)} local session lookup(s) failed"
                    )
        before = stamps.result() if stamps else {}
        pending = {}
        for model in args.models:
            revision = before.get(model, {}).get("revision")
            report = index.cached(args.host, model, revision)
            if report is not None:
                if "available_bytes" in before.get(model, {}):
                    report["available_bytes"] = before[model]["available_bytes"]
                report.pop("drive", None)
                data[model] = report
                continue
            if model == "qwen4":
                job = pool.submit(native_disk, args.host)
            else:
                job = pool.submit(legacy_disk, args.host, audit=audit)
            pending[job] = model

        # A fresh legacy audit already samples the drive. A cached audit
        # must not freeze device counters for the lifetime of the index.
        drive = (
            pool.submit(drive_probe, args.host)
            if "qwen3.8" not in pending.values()
            else None
        )

        def checking():
            if not progress or not pending:
                return
            partial = {
                **data,
                "errors": list(data["errors"]),
                "observed_at": time.time(),
            }
            for model in pending.values():
                guard = before.get(model, {})
                partial[model] = {
                    "checking": True,
                    "labels": guard.get("labels", {}),
                    "chats": [
                        {"id": key, "state": "checking", "abi": None, "generation": g}
                        for key, g in guard.get("generations", {}).items()
                    ],
                }
            progress(partial)

        checking()
        for job in as_completed(list(pending)):
            model = pending.pop(job)
            try:
                info = job.result()
                revision = before.get(model, {}).get("revision")
                if revision:
                    after = revisions(args.host, [model]).get(model, {}).get("revision")
                    if after == revision:
                        info["store_revision"] = revision
                        if model == "qwen3.8":
                            info["chat_revisions"] = before[model].get(
                                "chat_revisions", {}
                            )
                        index.remember(args.host, model, revision, info)
                    else:
                        info["changed"] = True
                data[model] = info
            except ERRORS as error:
                data["errors"].append(f"{model} storage: {error}")
            checking()
        if drive is not None:
            model = "qwen3.8" if "qwen3.8" in data else "qwen4"
            if model in data:
                data[model] = {**data[model], "drive": drive.result()}
        if guest is not None:
            try:
                # The dashboard may still be rendering the provisional inventory.
                # Publish new maps without mutating any already visible rows.
                remote = guest.result()
                if remote:
                    data["local"] = {
                        model: remote.get(model, {}) | entries
                        for model, entries in data["local"].items()
                    }
            except ERRORS:
                data["errors"].append("Opsec Pi session discovery unavailable")
    data["observed_at"] = time.time()
    return data


get = store.get


def pi_previews():
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    previews = {}
    try:
        directory = runtime.lstat()
        if (
            directory.st_uid != os.getuid()
            or directory.st_mode & 0o077
            or runtime.is_symlink()
        ):
            return {}
        paths = list(runtime.glob("aimgr-preview-*.sock"))
    except OSError:
        return {}
    deadline = time.monotonic() + 0.4
    for path in paths:
        if time.monotonic() >= deadline:
            break
        try:
            with socket.socket(socket.AF_UNIX) as sock:
                sock.settimeout(0.08)
                sock.connect(str(path))
                pid, uid, _ = struct.unpack(
                    "3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
                )
                if uid != os.getuid() or path.name != f"aimgr-preview-{pid}.sock":
                    continue
                with sock.makefile("rb") as stream:
                    item = json.loads(stream.readline(1024))
            if isinstance(item, dict):
                previews[pid] = item
        except (OSError, ValueError):
            continue
    return previews


def apply_preview(row, session, model, sample):
    if (
        row.get("phase")
        or row.get("generation_behind")
        or not session.get("session_hash")
    ):
        return
    processes = row.get("active_processes") or []
    if len(processes) != 1:
        return
    item = sample.get("previews", {}).get(processes[0]["pid"], {})
    if item.get("session") != session["session_hash"] or item.get("model") != model:
        return
    revision = (
        sample.get("cache_revision")
        if worker_for(model) == "qwen4"
        else row.get("reuse_revision")
    )
    if session.get("ambiguous") or (
        item.get("transcript") and item["transcript"] != session.get("transcript")
    ):
        return
    if revision is None or item.get("revision") != revision:
        return
    total, matched = item.get("total"), item.get("matched")
    if not live.count(total) or not total or not live.count(matched) or matched > total:
        return
    # Match Pi's footer. The preview adds a synthetic next-message boundary.
    context = item.get("context")
    if not live.count(context) or not context:
        context = (
            row.get("last_turn_tokens") if not row.get("pending_messages") else None
        )
    if live.count(context) and context:
        total = min(total, context)
    row.update(
        reuse_source="Pi prompt preview",
        context_tokens=total,
        matched_tokens=min(total, matched),
        cold_tokens=max(0, total - matched),
    )
    if matched == 0:
        row.update(
            gpu_tokens=0,
            ram_tokens=0,
            disk_tokens=0 if worker_for(model) == "qwen4" else None,
        )
    else:
        # Never mix another branch's saved length with the preview.
        row["disk_tokens"] = None
    for component in ("gpu", "ram", "disk"):
        value = item.get(component)
        if live.count(value) and (
            value <= matched
            or (
                component == "disk"
                and worker_for(model) == "qwen3.8"
                and value <= item["total"]
            )
        ):
            row[component + "_tokens"] = min(total, value)
    return item


def collect_live(args, **_):
    result = {"errors": [], "states": {}, "observed_at": time.time()}
    try:
        sample = get("/v1/telemetry?detail=workers")
        if sample.get("schema") != "urn:aimgr:telemetry:v1":
            raise ValueError("Unrecognised aimgr telemetry")
        hardware = sample.get("hardware")
        if isinstance(hardware, dict):
            result["hardware"] = {
                key: value for key, value in hardware.items() if live.finite(value)
            }
        for model in args.models:
            row = sample["worker_status"][WORKERS[model]]
            if not isinstance(row["state"], str):
                raise TypeError("Invalid worker state")
            result["states"][model] = row["state"]
        if "qwen4" in args.models and result["states"]["qwen4"] != "offline":
            inference = sample.get("inference")
            if isinstance(inference, dict):
                result["pool"] = {
                    k: v
                    for k, v in inference.items()
                    if k
                    in (
                        "kv_tokens_used",
                        "kv_tokens_max",
                        "kv_bytes_used",
                        "kv_bytes_total",
                    )
                    and live.count(v)
                }
            inventory = get("/sessions")
            result["cache_revision"] = inventory.get("cache_revision")
            sessions = inventory.get("sessions")
            if not isinstance(sessions, list) or not all(
                isinstance(s, dict) for s in sessions
            ):
                raise ValueError("Invalid native session inventory")
            result["sessions"] = sessions
            native = sample["worker_status"][WORKERS["qwen4"]]
            if (
                any(
                    source.get(key)
                    for source in (native, inference)
                    if isinstance(source, dict)
                    for key in ("in_flight", "waiting")
                )
                or native["state"] == "generating"
            ):
                requests = get("/stats").get("requests")
                if isinstance(requests, list):
                    result["requests"] = [r for r in requests if isinstance(r, dict)]
    except (*ERRORS, KeyError, TypeError) as error:
        result["errors"].append(f"aimgr: {error}")
    if "qwen3.8" in args.models and result["states"].get("qwen3.8") not in (
        None,
        "offline",
    ):
        try:
            sample = live.read_sample(args.telemetry / "telemetry-v1.json")
            if sample.get("scheduler") and sample.get("phases"):
                # A queued request can precede the first cache publication.
                result["phases"], _ = live.phase_rows(sample, time.time() * 1000)
            cache = sample.get("cache")
            if (
                cache
                and cache["live"]
                and live.count(cache.get("observed_at_ms"))
                and -1000
                <= time.time() * 1000 - cache["observed_at_ms"]
                <= live.STALE_MS
            ):
                result["coverage"] = cache
                if sample.get("scheduler"):
                    worker = sample.get("worker") or {}
                    if worker.get("pid") == sample["scheduler"].get("pid"):
                        result["handover_bytes"] = worker.get("allocated_bytes")
        except (OSError, ValueError):
            pass  # The Pi telemetry publisher is optional. Never use stale data.
    if not args.no_sessions and any(
        state not in ("offline", "unknown") for state in result["states"].values()
    ):
        result["previews"] = pi_previews()
    return result


def memory(device, host):
    return "+".join(
        k for k, n in (("VRAM", device), ("RAM", host)) if live.count(n) and n
    )


def native_rows(disk, sample, projects):
    # The same label can have multiple branches. Keep each live worker row
    # distinct and never sum overlapping prefix blocks or resume lengths.
    remaining = dict(disk.get("labels", {}))
    for row in sample.get("sessions", []):
        match = store.LABEL.fullmatch(str(row.get("label", "")))
        if not match:
            continue
        key = match[1]
        remaining.pop(key, None)
        yield {
            "id": key,
            "project": projects.get(key),
            "state": "live",
            "worker_id": row.get("id"),
            "context_tokens": row.get("tokens"),
            "gpu_blocks": row.get("on_device"),
            "ram_blocks": row.get("on_host"),
            "snapshot_bytes": row.get("snap_bytes"),
            "snapshot_count": row.get("snapshots"),
            "memory": memory(row.get("on_device"), row.get("on_host")),
            "resume_tokens": row.get("resume_tokens"),
            "disk_tokens": row.get("disk_tokens"),
            "indexed": key in disk["labels"] if "labels" in disk else None,
            "label_updated_at": disk.get("labels", {}).get(key),
        }
    for key, updated_at in remaining.items():
        yield {
            "id": key,
            "project": projects.get(key),
            "state": "indexed",
            "indexed": True,
            "label_updated_at": updated_at,
            "resume_tokens": None,
            "disk_tokens": disk.get("saved_tokens", {}).get(key),
        }


def legacy_rows(disk, sample):
    cache = sample.get("coverage", {})
    remaining = {
        (cache["abi"], c["chat_id"], c["generation"]): c for c in cache.get("chats", [])
    }
    abi = cache.get("abi") or disk.get("expected_abi")
    for key, generation in sample.get("phases", {}):
        remaining.setdefault((abi, key, generation), {})
    for row in disk.get("chats", []):
        entry = remaining.pop((row["abi"], row["id"], row["generation"]), {})
        yield {
            **row,
            "_entry": entry,
            "memory": memory(entry.get("gpu_tokens"), entry.get("ram_tokens")),
        }
    for (abi, key, generation), entry in remaining.items():
        yield {
            "id": key,
            "abi": abi,
            "generation": generation,
            "state": "live",
            "memory": memory(entry.get("gpu_tokens"), entry.get("ram_tokens")),
            "disk_tokens": entry.get("disk_saved_tokens"),
            "_entry": entry,
        }


def add_residency(row, sample, same_generation):
    entry = row.pop("_entry", {})
    cache = sample.get("coverage", {})
    if not cache or row.get("abi") != cache.get("abi"):
        return
    row["reuse_revision"] = (
        entry.get("reuse_revision") if entry else cache.get("reuse_revision")
    )
    context = row.get("last_turn_tokens") if same_generation else None
    counts = live.cache_breakdown(cache, entry or None, context)
    row.update(
        gpu_tokens=counts["gpu"],
        ram_tokens=counts["ram"],
        context_tokens=counts["context"],
    )
    saved = entry.get("disk_saved_tokens")
    if live.count(saved):
        row["disk_tokens"] = saved
        if live.count(entry.get("disk_tokens")):
            row["save_pending"] = entry["disk_tokens"] > saved


def request_tokens(row, phase, prompt, computed, cached):
    # A cache hit at admission and remaining prefill are distinct measurements.
    # Newly computed tokens reduce cold work but were never cache hits.
    if not live.count(prompt) or not prompt:
        return
    row["context_tokens"] = prompt
    if phase not in ("prefill", "decode", "generate"):
        return
    if live.count(cached) and cached <= prompt:
        row["matched_tokens"] = cached
        row["reuse_source"] = "Current worker request"
    if phase in ("decode", "generate"):
        row["cold_tokens"] = 0
    elif live.count(computed) and row.get("matched_tokens", 0) <= computed <= prompt:
        row["cold_tokens"] = prompt - computed


def add_requests(rows, requests):
    # Session and request IDs are distinct. Never assign one request to
    # multiple saved branches that happen to share its Pi label.
    by_id = {}
    for row in rows:
        by_id.setdefault(row["id"], []).append(row)
    for req in requests:
        match = store.LABEL.fullmatch(str(req.get("session_id", "")))
        if not match or req.get("state") not in {
            "prefill",
            "decode",
            "restoring",
            "waiting",
            "preempted",
        }:
            continue
        key = match[1]
        branches = by_id.get(key, [])
        if len(branches) == 1 and "phase" not in branches[0]:
            row = branches[0]
        else:
            row = {"id": key, "state": "live"}
            rows.append(row)
        row["phase"] = req["state"]
        prompt, saved = req.get("prompt"), req.get("disk_saved_tokens")
        # A live request can diverge from the last session under the same label.
        row["disk_tokens"] = (
            saved
            if live.count(prompt) and live.count(saved) and saved <= prompt
            else None
        )
        if req.get("restoring") is True:
            row["phase"] = "restoring"
        request_tokens(
            row, row["phase"], prompt, req.get("computed"), req.get("cached")
        )
        for source, field in (
            ("vram_tokens", "gpu_tokens"),
            ("ram_tokens", "ram_tokens"),
        ):
            if live.count(req.get(source)):
                row[field] = req[source]


def disk_status(model, info, row, sample):
    if row.get("state", "unknown") == "unknown" or not info:
        return "Unknown", "Storage information unavailable"
    if model == "qwen4":
        if row["id"] in info.get("labels", {}):
            return info.get("checks", {}).get(
                row["id"], ("Unknown", "No checkpoint check available")
            )
        if row.get("disk_tokens"):
            return (
                "Partial",
                "Worker reports durable tokens without a saved session label",
            )
        return "No snapshot", "No saved session label. Shared prefixes may still match"
    if row["state"] in ("no snapshot", "live"):
        return "No snapshot", "No saved manifest for this generation"
    abi = (sample.get("coverage") or {}).get("abi") or info.get("expected_abi")
    if row["state"] == "busy":
        return "Unknown", "Snapshot was changing during inspection"
    if abi and row.get("abi") and abi != row["abi"]:
        return "Incompatible", "Snapshot format differs from the worker data ABI"
    if row["state"] == "incomplete":
        if "INCOMPLETE_PUBLICATION" in row.get("issues", []) and live.count(
            row.get("disk_tokens")
        ):
            return (
                "Incomplete",
                "Latest save failed. Disk tok counts the previous intact publication",
            )
        return "Incomplete", "Snapshot failed manifest or block checks"
    if row.get("generation_behind"):
        return "Outdated", "Saved generation differs from the current Pi session"
    if not abi or not row.get("abi") or row["state"] != "ready":
        return "Unknown", "Cannot confirm the deployed data ABI or snapshot readiness"
    if (
        row.get("save_pending")
        or row.get("pending_messages")
        or (
            live.count(row.get("last_turn_tokens"))
            and live.count(row.get("published_tokens"))
            and row["published_tokens"] < row["last_turn_tokens"]
        )
    ):
        return "Partial", "The saved snapshot may cover only an earlier prefix"
    return (
        "Compatible",
        "Worker data ABI matches and the manifest and block checks passed",
    )


def full_model(model, info):
    return info.get("model") or (
        legacy.MODEL if model == "qwen3.8" else "qwen4-35b-a3b-uncensored"
    )


ACTIVITY = {
    "admission": "Preparing",
    "gpu_queue": "Queued",
    "waiting": "Queued",
    "priority_wait": "Queued",
    "priority_preempt": "Queued",
    "tool_grace": "Queued",
    "preempted": "Paused",
    "cache_lookup": "Preparing",
    "cache_update": "Preparing",
    "ram_allocation": "Preparing",
    "handover": "Restoring",
    "cache_restore": "Restoring",
    "restoring": "Restoring",
    "prefill": "Prefilling",
    "decode": "Generating",
    "generate": "Generating",
    "complete": "Idle",
}


def chat_activity(model, row, info, sample):
    phase = row.get("phase")
    if model == "qwen3.8":
        abi = sample.get("coverage", {}).get("abi") or info.get("expected_abi")
        if row.get("abi") == abi:
            current = sample.get("phases", {}).get((row["id"], row.get("generation")))
            if current:
                phase = current.get("phase")
                row["phase"] = live.PHASES.get(phase, "Preparing")
                request_tokens(
                    row,
                    phase,
                    current.get("input_tokens"),
                    current.get("computed_tokens"),
                    current.get("cached_tokens"),
                )
    if phase:
        return ACTIVITY.get(phase, "Unknown")
    state = sample.get("states", {}).get(model)
    if state in ("idle", "offline"):
        return "Idle"
    if state in (None, "unknown", "unavailable", "unreachable"):
        return "Unknown"
    return (
        "Idle"
        if ("requests" if model == "qwen4" else "phases") in sample
        else "Unknown"
    )


def chat_rows(model, disk, sample):
    info = disk.get(model, {})
    local = disk.get("local", {}).get(model, {})
    if model == "qwen4":
        rows = list(native_rows(info, sample, disk.get("projects", {})))
        add_requests(rows, sample.get("requests", []))
    else:
        rows = list(legacy_rows(info, sample))
    seen = Counter(row["id"] for row in rows)
    for key, summary in local.items():
        if key not in seen and summary["used"]:
            rows.append(
                {"id": key, "state": "no snapshot" if model in disk else "unknown"}
            )
    for row in rows:
        session = local.get(row["id"], {})
        if model == "qwen4":
            row.update(info.get("chat_traffic", {}).get(row["id"], {}))
        # Keep the original write-only field for JSON consumers.
        if "written_bytes" in row:
            row["traffic_bytes"] = row["written_bytes"]
        for field in (
            "origin",
            "title",
            "project",
            "active_processes",
            "last_turn_tokens",
            "pending_messages",
        ):
            if field in session and session[field] is not None:
                row[field] = session[field]
        same = not session or row.get("generation") in (
            None,
            session["local_generation"],
        )
        if not same:
            row["active_processes"] = []
        if model == "qwen3.8":
            add_residency(row, sample, same)
            if not same:
                row["generation_behind"] = True
        row["activity"] = chat_activity(model, row, info, sample)
        if row.get("state") == "no snapshot" and not info.get("issues"):
            row["disk_tokens"] = 0
        if same and not live.count(row.get("context_tokens")):
            row["context_tokens"] = row.get("last_turn_tokens")
        preview = None
        if seen[row["id"]] <= 1 and sample.get("states", {}).get(model) not in (
            None,
            "unknown",
            "unreachable",
            "unavailable",
            "offline",
        ):
            preview = apply_preview(row, session, full_model(model, info), sample)
        if (
            not preview
            and session
            and not row.get("phase")
            and same
            and seen[row["id"]] <= 1
            and info.get("store_revision")
        ):
            revision = (
                sample.get("cache_revision")
                if model == "qwen4"
                else row.get("reuse_revision")
            )
            preview = index.closed_measurement(
                session, full_model(model, info), revision
            )
            if preview:
                ctx = min(preview["context"], preview["total"])
                row.update(context_tokens=ctx, disk_tokens=min(ctx, preview["disk"]))
        if live.count(row.get("cold_tokens")) and live.count(row.get("context_tokens")):
            row["coverage"] = live.coverage_state(
                row["context_tokens"], row["cold_tokens"]
            )
        row["disk_status"], row["disk_reason"] = disk_status(model, info, row, sample)
        if not disk.get("audit"):
            disk_reuse(row, model, info, session, preview, seen[row["id"]] > 1)
        storage_bytes(row, model, info)
        yield row


def storage_bytes(row, model, info):
    # Match storage by label even when the projected prompt or generation differs.
    if info.get("checking") or info.get("changed"):
        row.pop("disk_bytes", None)
        return
    if model == "qwen4":
        usage = info.get("label_usage", {}).get(row["id"])
        if usage:
            row["disk_usage"] = usage
            for field in ("shared_bytes", "exclusive_bytes"):
                if field in usage:
                    row[field] = usage[field]
            row["disk_bytes"] = (
                usage["label_bytes"] + usage["block_bytes"] + usage["checkpoint_bytes"]
            )
            return
    if (
        row["disk_status"] == "No snapshot"
        and not info.get("issues")
        and not row.get("disk_tokens")
        and (model == "qwen3.8" or "labels" in info)
    ):
        row.setdefault("disk_bytes", 0)


def disk_reuse(row, model, info, session, preview, multiple):
    """Keep physical inventory and live progress separate from disk-only replay."""
    status, reason = row["disk_status"], row["disk_reason"]
    durable = row.get("disk_tokens")
    row["saved_tokens"] = (
        info.get("saved_tokens", {}).get(row["id"])
        if model == "qwen4"
        else row.get("published_tokens")
    )
    source = None
    if info.get("checking"):
        status, reason = "Checking", "Revalidating changed snapshot storage"
    elif info.get("changed"):
        status, reason = (
            "Unverified",
            "Snapshot changed during inspection. Refresh to retry",
        )
    elif status == "Incompatible":
        pass
    elif multiple and not row.get("phase"):
        status, reason = "Unverified", "Multiple branches share the same chat identity"
    elif status == "Outdated":
        status, reason = (
            "Invalidated",
            "Snapshot belongs to a different compaction generation",
        )
    elif preview and live.count(durable):
        source = "Pi disk preview"
        index.evidence(row, session, model, info, preview)
    elif row.get("phase") and model == "qwen4" and live.count(durable):
        source = "Current prompt disk probe"
    elif row.get("phase"):
        status, reason = (
            "Unverified",
            "No disk-only measurement for the current request",
        )
    elif proof := index.evidence(row, session, model, info, None):
        row["context_tokens"], durable = proof["context"], proof["disk"]
        source = "Indexed Pi disk preview"
    elif (
        status == "No snapshot"
        and model == "qwen3.8"
        and row["state"] == "no snapshot"
        and not row.get("pending_messages")
        and info.get("expected_abi")
        and not info.get("issues")
        and not session.get("partial")
        and not session.get("ambiguous")
    ):
        durable = 0
        source = "No durable generation"
    else:
        if not session:
            reason = "No matching local Pi session"
        elif session.get("proof"):
            reason = "Snapshot, session or prompt inputs require a fresh preview"
        else:
            reason = "No verified disk preview for the current prompt"
        if status not in ("Incomplete", "No snapshot"):
            status = "Unverified"
    context = row.get("context_tokens")
    if source and live.count(context) and context > 0 and durable <= context:
        row["disk_matched_tokens"] = durable
        row["disk_cold_tokens"] = context - durable
        row["disk_source"] = source
        status = (
            "Reusable"
            if durable == context
            else "Partial"
            if durable
            else "Invalidated"
        )
        if source == "No durable generation":
            status = "No snapshot"
        reason = f"{source} · {durable:,} of {context:,} existing tokens on disk"
    elif source and status != "No snapshot":
        status, reason = "Unverified", "Current context length is unavailable"
    row["reuse_status"], row["reuse_reason"] = status, reason


def report(args, disk, sample):
    result = {
        "host": args.host,
        "storage_at": disk.get("observed_at"),
        "hardware": sample.get("hardware"),
        "local_transcript_bytes": disk.get("local_transcript_bytes"),
        "telemetry_at": sample.get("observed_at"),
        "workers": {},
        "errors": disk.get("errors", []) + sample.get("errors", []),
    }
    for model in args.models:
        info = disk.get(model, {})
        worker = {
            k: v
            for k, v in info.items()
            if k
            not in (
                "chats",
                "labels",
                "checks",
                "saved_tokens",
                "chat_revisions",
                "chat_traffic",
                "label_usage",
            )
        }
        worker["model"] = full_model(model, info)
        worker["state"] = sample.get("states", {}).get(model, "unknown")
        if model == "qwen4" and sample.get("pool"):
            worker["pool"] = sample["pool"]
        if model == "qwen3.8" and "handover_bytes" in sample:
            worker["handover_bytes"] = sample["handover_bytes"]
        rows = chat_rows(model, disk, sample)
        worker["chats"] = [
            row
            for row in rows
            if not args.chat
            or row["id"].startswith(args.chat.lower())
            or args.chat.casefold() in str(row.get("project") or "").casefold()
            or args.chat.casefold() in chat_title(row).casefold()
        ]
        worker["chats"].sort(key=lambda row: (chat_title(row).casefold(), row["id"]))
        result["workers"][model] = worker
    return result


def verify_report(data, selector):
    matches = [
        (model, row)
        for model, worker in data["workers"].items()
        for row in worker["chats"]
    ]
    exact = [
        (m, r)
        for m, r in matches
        if r["id"] == selector.lower()
        or chat_title(r).casefold() == selector.casefold()
    ]
    matches = exact or matches
    identities = {(m, r["id"]) for m, r in matches}
    if len(identities) > 1:
        data["errors"].append(
            "Ambiguous chat. Select a chat ID or narrow the search with --model."
        )
        return [*data["errors"], *(f"{m}  {key}" for m, key in sorted(identities))]
    if not matches:
        return [*data["errors"], "No matching chat records."]
    output = list(data["errors"])
    for worker in data["workers"].values():
        worker["chats"] = []
    for model, row in matches:
        worker = data["workers"][model]
        worker["chats"].append(row)
        if row.get("reuse_source"):
            total, matched = row["context_tokens"], row["matched_tokens"]
            meaning = "matched at admission" if row.get("phase") else "reusable"
            message = f"{row['reuse_source']} · {matched:,} / {total:,} {meaning} · {tokens(row.get('cold_tokens'))} cold"
        elif live.count(row.get("cold_tokens")):
            message = f"Current worker request · {row['cold_tokens']:,} cold · original cache hit unknown"
        elif worker["state"] in ("offline", "unknown"):
            message = f"Prompt reuse unconfirmed · worker {worker['state']}"
        else:
            message = "Prompt reuse unconfirmed · no current Pi preview or request"
        row["verification"] = message
        output.extend(
            (
                f"{chat_title(row)} · {worker['model']} · {row['id']}",
                f"Disk status · {row['reuse_status']} · {row['reuse_reason']}",
                f"Storage · {row['disk_status']} · {row['disk_reason']}",
                f"Disk tok · {tokens(row.get('disk_matched_tokens'))} · Cold tok · {tokens(row.get('disk_cold_tokens'))}",
                message,
            )
        )
    return [legacy.clean(line) for line in output]


def audit_report(data):
    # This is a storage audit. Live rows can be absent while the worker is offline.
    out = [f"KV cache audit · {data['host']}"]
    for model, worker in data["workers"].items():
        findings = list(worker.get("issues", []))
        for chat in worker["chats"]:
            findings.extend(
                f"{chat['id'][:12]}  {code}" for code in chat.get("issues", [])
            )
        worker["findings"] = findings
        if "allocated_bytes" not in worker:
            status = "storage unavailable"
        else:
            status = f"{len(worker['chats'])} records · {len(findings)} finding{'s' if len(findings) != 1 else ''}"
        out.append(f"{model} · {status}")
        out.extend(f"  {finding}" for finding in findings)
    out.extend(data["errors"])
    return [legacy.clean(line) for line in out]


def tokens(n):
    return f"{n:,}" if live.count(n) else "-"


def size(n):
    return legacy.human(n) if live.count(n) else "-"


def short_path(value):
    return legacy.clean(value).replace(str(Path.home()) + "/", "~/", 1)


def chat_title(row):
    return short_path(row.get("title") or row.get("project") or row["id"][:12])


def disk_size(n):
    if not live.count(n):
        return "-"
    if n < 1024:
        return f"{n} B"
    if n >= 1024**3:
        return f"{n / 1024**3:.2f} GiB"
    return size(n)


def diagnostics(result, details):
    out = []
    worker = result["workers"].get("qwen3.8", {})
    native = result["workers"].get("qwen4", {})
    for model, entry in (("Qwen4", native), ("Qwen3.8", worker)):
        traffic = entry.get("traffic", {})
        if not traffic:
            continue
        line = f"{model} snapshot traffic"
        if traffic.get("since"):
            line += f" since {traffic['since'][:10]}"
        line += (
            f" · reads {size(traffic.get('read_file_bytes'))}"
            f" · writes {size(traffic.get('written_file_bytes'))}"
        )
        if model == "Qwen3.8":
            line += (
                f" ({size(traffic.get('deleted_written_file_bytes'))} from deleted chats)"
                f" · files {size(worker.get('file_bytes'))} · filesystem free {size(worker.get('available_bytes'))}"
            )
        out.append(line)
        if traffic.get("complete") is False or traffic.get("untracked_chats"):
            missing = traffic.get("untracked_chats")
            reason = (
                f"{missing} chat{'s' if missing != 1 else ''} without counters"
                if missing
                else "only recorded transfers are included"
            )
            out.append(f"{model} traffic history incomplete · {reason}")
    if live.count(worker.get("handover_bytes")):
        out.append(f"Handover RAM {size(worker['handover_bytes'])} allocated")
    drive = worker.get("drive") or native.get("drive", {})
    if drive.get("available"):
        line = (
            f"{drive.get('model', 'Drive')} · since boot · reads {size(drive.get('host_read_bytes_since_boot'))}"
            f" · writes {size(drive.get('host_written_bytes_since_boot'))}"
        )
        smart = drive.get("smart", {})
        if smart.get("available"):
            line += (
                f" · lifetime reads {size(smart.get('lifetime_host_read_bytes'))}"
                f" · writes {size(smart.get('lifetime_host_written_bytes'))}"
                f" · endurance used {tokens(smart.get('percentage_used'))}% · media errors {tokens(smart.get('media_errors'))}"
            )
            if smart.get("age_seconds") is not None:
                line += f" · SMART {int(smart['age_seconds'])}s ago"
            if smart.get("critical_warnings"):
                line += f" · SMART warning {smart['critical_warnings']}"
        out.append(line)
    if details and worker.get("storage"):
        out.append(
            "Storage · "
            + " · ".join(
                f"{k.replace('_', ' ')} {size(v['file_bytes'])}"
                for k, v in worker["storage"].items()
                if v["file_bytes"]
            )
        )
    return out


def lines(result, details=False):
    heading = f"KV cache · {result['host']}"
    hardware = result.get("hardware") or {}
    if all(
        live.count(hardware.get(k))
        for k in ("junction_millicelsius", "edge_millicelsius", "fan_percent")
    ):
        heading += (
            f" · GPU junction {hardware['junction_millicelsius'] / 1000:.0f}°C · edge {hardware['edge_millicelsius'] / 1000:.0f}°C"
            f" · fan {hardware['fan_percent']}% · VRAM {size(hardware.get('vram_used_bytes'))} / {size(hardware.get('vram_total_bytes'))}"
        )
    if live.count(result.get("local_transcript_bytes")):
        heading += f" · local transcripts {size(result['local_transcript_bytes'])}"
    out = [heading]
    for model, worker in result["workers"].items():
        usage = size(worker.get("allocated_bytes"))
        what = "shared store" if model == "qwen4" else "snapshot storage"
        if worker.get("storage") == "chat-store-v1":
            what = "chat snapshots"
            if worker.get("budget_bytes"):
                usage += f" / {size(worker['budget_bytes'])}"
            usage += f" · unreferenced {size(worker['unreferenced_bytes'])}"
        label = "Qwen4" if model == "qwen4" else "Qwen3.8"
        count = len({row["id"] for row in worker["chats"]})
        out.append(
            f"{label} · {worker['state']} · {what} {usage} · {count} chat{'s' if count != 1 else ''}"
        )
        pool = worker.get("pool", {})
        if "kv_tokens_used" in pool and "kv_tokens_max" in pool:
            out[-1] += (
                f" · KV {pool['kv_tokens_used']:,} / {pool['kv_tokens_max']:,} tok"
            )
        if "kv_bytes_used" in pool:
            out[-1] += (
                f" · {size(pool['kv_bytes_used'])} / {size(pool.get('kv_bytes_total'))}"
            )
        if details and worker.get("path"):
            out.append(worker["path"])
        if worker.get("issues"):
            out.append("Storage warnings · " + ", ".join(sorted(set(worker["issues"]))))
    out.extend(diagnostics(result, details))
    out.extend(result["errors"])
    out.append(
        "Disk tok = verified disk match · Cold tok = context to recompute from disk alone · - = unverified"
    )
    entries = sorted(
        (
            (worker["model"].partition("-uncensored")[0], row)
            for worker in result["workers"].values()
            for row in worker["chats"]
        ),
        key=lambda pair: (chat_title(pair[1]).casefold(), pair[0], pair[1]["id"]),
    )
    all_rows = [row for _, row in entries]
    model_width = max([5, *(len(model) for model, _ in entries)])
    width = max([18, *(min(32, len(chat_title(row))) for row in all_rows)])
    out.append(
        f"{'CHAT':{width}} {'Disk status':12} {'MODEL':{model_width}} {'Activity':10}"
        f" {'GPU tok':>9} {'RAM tok':>9} {'Disk tok':>9} {'Cold tok':>9} {'Context tok':>11}"
        f" {'Disk bytes':>11} {'Exclusive':>11} {'Reads':>11} {'Writes':>11}"
    )
    header = len(out)
    for model, row in entries:
        title = chat_title(row)
        if len(title) > width:
            title = title[: width - 1] + "…"
        out.append(
            f"{title:{width}} {row.get('reuse_status', row['disk_status']):12} {model:{model_width}} {row['activity']:10}"
            f" {tokens(row.get('gpu_tokens')):>9} {tokens(row.get('ram_tokens')):>9}"
            f" {tokens(row.get('disk_matched_tokens')):>9} {tokens(row.get('disk_cold_tokens')):>9}"
            f" {tokens(row.get('context_tokens')):>11} {disk_size(row.get('disk_bytes')):>11}"
            f" {disk_size(row.get('exclusive_bytes')):>11} {size(row.get('read_bytes')):>11} {size(row.get('written_bytes', row.get('traffic_bytes'))):>11}"
        )
        if details:
            out.append(f"  Chat {row['id']} · {chat_title(row)}")
            out.append(
                f"  Disk status · {row.get('reuse_status')} · {row.get('reuse_reason')}"
            )
            out.append(
                f"  Storage · {row['disk_status']} · {row['disk_reason']} · saved {tokens(row.get('saved_tokens'))}"
            )
            if usage := row.get("disk_usage"):
                out.append(
                    f"  Disk bytes · {usage['blocks']:,} blocks ({disk_size(usage['block_bytes'])})"
                    f" · {usage['checkpoints']:,} checkpoints ({disk_size(usage['checkpoint_bytes'])})"
                    f" · label {disk_size(usage['label_bytes'])} · slots can be shared across chats"
                )
            if row.get("reuse_source"):
                out.append(
                    f"  Live reuse · {row['reuse_source']} · remaining prefill {tokens(row.get('cold_tokens'))}"
                )
            if live.count(row.get("published_tokens")) or live.count(
                row.get("last_turn_tokens")
            ):
                out.append(
                    f"  Published / last turn · {tokens(row.get('published_tokens'))} / {tokens(row.get('last_turn_tokens'))}"
                )
            if row.get("coverage_percent") is not None:
                out.append(
                    f"  Blocks · {row['valid_blocks']}/{row['expected_blocks']} {row['coverage_percent']:.0f}%"
                )
            elif live.count(row.get("gpu_blocks")) or live.count(row.get("ram_blocks")):
                out.append(
                    f"  Blocks · {tokens(row.get('gpu_blocks'))} GPU {tokens(row.get('ram_blocks'))} RAM"
                )
            handover = row.get("handover") or {}
            if live.count(handover.get("data_bytes")) or handover.get("gpu"):
                pinned = size(handover.get("data_bytes"))
                if handover.get("gpu"):
                    pinned = pinned + " + GPU" if handover.get("data_bytes") else "GPU"
                out.append(f"  Handover RAM · {pinned}")
            tail = (row.get("tail") or {}).get("bytes")
            if live.count(tail):
                out.append(f"  Tail RAM · {size(tail)}")
            if row.get("memory"):
                out.append(f"  Memory · {row['memory']}")
            if live.count(row.get("resume_tokens")):
                out.append(f"  Resume · {tokens(row['resume_tokens'])} tokens")
            if row.get("coverage"):
                out.append(f"  Cache coverage · {row['coverage']}")
            if row.get("save_pending"):
                out.append("  Checkpoint pending")
            if row.get("generation_behind"):
                out.append("  Old generation")
            elif row.get("pending_messages"):
                out.append("  Local changes")
            if live.count(row.get("snapshot_bytes")):
                out.append(
                    f"  {tokens(row.get('snapshot_count'))} snapshots · {size(row['snapshot_bytes'])}"
                )
            if row.get("label_updated_at") is not None:
                stamp = time.localtime(row["label_updated_at"])
                out.append(time.strftime("  Label updated %Y-%m-%d %H:%M:%S %Z", stamp))
            if row.get("worker_id") is not None:
                out.append(f"  Worker session {row['worker_id']}")
            if row.get("abi"):
                out.append(f"  ABI {row['abi']}")
            if "allocated_bytes" in row:
                out.append(f"  Allocated {legacy.human(row['allocated_bytes'])}")
            if row.get("issues"):
                out.append("  " + ", ".join(row["issues"]))
    if len(out) == header:
        out.append("No matching chat records.")
    return [legacy.clean(line) for line in out], header


class DiskInventory(live.Inventory):
    def __init__(self, args):
        super().__init__(args, self.scan)

    def scan(self, args, **_):
        def progress(partial):
            self.completed_at = time.monotonic()
            self.report = partial

        return collect_disk(args, progress=progress)


def dashboard(disk, sample, error, inventory, args, *, issues=False):
    data = report(args, disk or {}, sample or {})
    if error or inventory.error:
        data["errors"].append(error or inventory.error)
    if not disk and not inventory.error:
        data["errors"].append("Reading snapshot storage…")
    rows, header = lines(data, details=issues)
    age = f"{int(time.monotonic() - inventory.completed_at)}s" if disk else "pending"
    return (
        rows,
        header,
        f" Disk scan {age} · ←/→ columns · ↑/↓ chats · r refresh · i details · q quit",
    )


class Reader:
    def __init__(self, args):
        poll_args = argparse.Namespace(**vars(args))
        poll_args.inventory_interval = args.interval
        self.poll = live.Inventory(poll_args, collect_live)

    def read(self):
        self.poll.refresh()
        return self.poll.report, self.poll.error


def clean_protection(roots):
    """Read fresh headers, including unused chats. Send only hashed identities."""

    def read_header(path):
        with legacy.audit.open_regular(path) as stream:
            header = json.loads(stream.readline(65536))
        sid = header.get("id") if isinstance(header, dict) else None
        if not isinstance(sid, str) or not sid or header.get("type") != "session":
            raise ValueError("Unrecognised Pi session header")
        return (
            legacy.js_digest([legacy.session_identity_path(path), sid]),
            hashlib.sha256(sid.encode()).hexdigest(),
        )

    sessions, errors = legacy.discover_sessions(roots, read_session=read_header)
    processes, warnings = legacy.discover_active_processes(roots)
    if errors or warnings:
        raise ValueError("Pi session or activity discovery failed. Cleanup cancelled")
    ids = {key for key, _ in sessions}
    active = {p["chat_id"] for p in processes}
    if not sessions or active - ids:
        raise ValueError(
            "Cannot establish local Pi session ownership. Cleanup cancelled"
        )
    return {"qwen3.8": sorted(ids), "qwen4": sorted({key for _, key in sessions})}


def clean_remote(categories, protected, apply):
    return maintenance_remote("kv_cache_clean", (categories, protected, apply))


def maintenance_remote(module, options):
    # Run the same modules as the local path. No installation on the AI host,
    # shell interpolation of chat metadata or dependency on the serving build.
    from qwen_r9700_lab import kv_cache_clean as clean
    from qwen_r9700_lab import kv_snapshot

    sources = {
        m.__name__.split(".")[-1]: Path(m.__file__).read_text()
        for m in (store, clean.cache, clean, kv_snapshot)
    }
    script = """import json, sys, types
package = types.ModuleType("maintenance")
package.__path__ = []
sys.modules[package.__name__] = package
for name, text in SOURCES.items():
    module = types.ModuleType("maintenance." + name)
    module.__package__ = package.__name__
    sys.modules[module.__name__] = module
    setattr(package, name, module)
    exec(compile(text, name + ".py", "exec"), vars(module))
print(json.dumps(getattr(package,MODULE).run(*OPTIONS)))
"""
    proc = subprocess.run(
        [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            "ai",
            "python3 -",
        ],
        input=f"SOURCES = {sources!r}\nMODULE = {module!r}\nOPTIONS = {options!r}\n"
        + script,
        text=True,
        capture_output=True,
        timeout=900 if module == "kv_snapshot" else 90,
        check=False,
    )
    if proc.returncode:
        raise ValueError(proc.stderr.strip() or "Remote cleanup failed")
    return json.loads(proc.stdout)


def clean_command(args, categories):
    from qwen_r9700_lab import kv_cache_clean as clean

    try:
        protected = clean_protection(list(project_roots()))
        if args.host == "local":
            report = clean.run(categories, protected, args.apply)
        else:
            report = clean_remote(categories, protected, args.apply)
    except ERRORS as error:
        report = {"dry_run": not args.apply, "entries": [], "errors": [str(error)]}
    rows = report["entries"]
    eligible = [row for row in rows if not row.get("blocked")]
    blocked = len(rows) - len(eligible)
    total = sum(row["file_bytes"] for row in eligible)
    report.update(
        blocked=blocked,
        eligible_bytes=total,
        removed_file_bytes=total if args.apply else 0,
    )
    if args.json:
        print(json.dumps(report))
    else:
        print("Cache cleanup" if args.apply else "Dry run · no files changed")
        for row in rows:
            label = row.get("title", "")
            if row["category"] == "diagnostics":
                label = "Pi model-switch diagnostic"
            status = row.get("blocked") or ("Removed" if args.apply else "Would remove")
            print(
                f"{row['model']:<8} {row['category']:<12} {row['id'][:12]}  {size(row.get('file_bytes')):>10}  {status}  {label}".rstrip()
            )
        amount = f"{total / 1024**3:.2f} GiB" if total >= 1024**3 else size(total)
        print(
            f"{len(eligible)} {'removed' if args.apply else 'eligible'} · {amount} · {blocked} blocked"
        )
        for error in report["errors"]:
            print(error, file=sys.stderr)
        if not args.apply and eligible:
            print(
                "Use --apply to remove eligible cache files. Pi transcripts are preserved."
            )
    return 2 if report["errors"] else int(args.apply and blocked > 0)


class Parser(argparse.ArgumentParser):
    def format_help(self):
        return HELP.replace("kv-cache", self.prog)


def main(argv=None, *, prog="kv-cache"):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["vllm"]:
        if any(flag in argv[1:] for flag in ("--help", "-h")):
            print(vllm_help(prog), end="")
            return 0
        return legacy.main(argv[1:])
    cli = Parser(prog=prog, allow_abbrev=False)
    cli.add_argument(
        "command",
        choices=(
            "status",
            "list",
            "show",
            "verify",
            "watch",
            "audit",
            "clean",
            "clear",
            "delete",
            "gc",
            "dedupe",
        ),
        nargs="?",
        default="status",
    )
    cli.add_argument("selector", nargs="?")
    cli.add_argument("--host", choices=("ai", "local"), default="ai")
    cli.add_argument("--model", choices=("all", *WORKERS, "qwen38"), action="append")
    cli.add_argument("--chat")
    cli.add_argument("--sessions-root", action="append")
    cli.add_argument("--no-sessions", action="store_true")
    cli.add_argument("--once", action="store_true")
    cli.add_argument("--json", action="store_true")
    cli.add_argument("--interval", type=float, default=5)
    cli.add_argument("--count", type=int, default=0)
    scope = {"synthetic": "qwen3.8", "diagnostics": "qwen3.8", "orphaned": "qwen4"}
    cli.add_argument("--category", choices=tuple(scope), action="append")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = cli.parse_args(argv)
    if args.command == "clear" and (not args.model or len(args.model) != 1):
        cli.error("clear requires exactly one explicit --model qwen4, qwen3.8 or all")
    args.model = args.model[-1] if args.model else "all"
    if args.command in ("clear", "delete", "gc", "dedupe"):
        import re

        from qwen_r9700_lab import kv_snapshot

        model = "qwen3.8" if args.model == "qwen38" else args.model
        if (
            args.category
            or args.chat is not None
            or args.no_sessions
            or args.sessions_root
            or (model == "all" and args.command != "clear")
        ):
            cli.error("Specify one --model and no session or category filters")
        if args.command == "clear":
            if args.selector is not None:
                cli.error(
                    "clear does not accept a chat selector. Use delete for a single chat"
                )
        elif args.command == "delete":
            if not re.fullmatch("[a-f0-9]{64}", args.selector or ""):
                cli.error("delete needs the full 64-character chat ID from show")
        elif args.selector or model != ("qwen4" if args.command == "gc" else "qwen3.8"):
            cli.error("Use gc --model qwen4 or dedupe --model qwen3.8")
        options = (model, args.command, args.selector, args.apply)
        try:
            result = (
                kv_snapshot.run(*options)
                if args.host == "local"
                else maintenance_remote("kv_snapshot", options)
            )
        except ERRORS as exc:
            print(str(exc), file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(result))
        else:
            action = "Applied" if args.apply else "Dry run"
            if args.command == "clear":
                for worker, row in result["models"].items():
                    print(
                        f"{action} · clear {worker} · {row['chats']} chats · {row['objects']:,} objects"
                        f" · {size(row['exclusive_bytes'])} exclusive payload"
                    )
                if model == "all":
                    print(
                        f"Total · {size(result['exclusive_bytes'])} exclusive payload"
                    )
            else:
                print(
                    f"{action} · {model} · {args.command} · {size(result['exclusive_bytes'])} exclusive payload"
                )
            if not args.apply:
                print("Stop the selected workers before using --apply.")
        return 0
    if args.command != "clean" and (args.apply or args.dry_run or args.category):
        cli.error("--apply, --dry-run and --category require clean")
    if (args.command in ("show", "verify")) != bool(args.selector) or (
        args.selector and args.chat
    ):
        cli.error("use show CHAT, verify CHAT or --chat CHAT")
    if not 1 <= args.interval <= 60 or args.count < 0:
        cli.error("use --interval 1 to 60 and a nonnegative --count")
    if args.model == "qwen38":
        args.model = "qwen3.8"
    args.chat = args.selector or args.chat
    args.models = list(WORKERS) if args.model == "all" else [args.model]
    if args.command == "clean":
        if (
            args.no_sessions
            or args.sessions_root
            or args.chat
            or args.count
            or args.once
        ):
            cli.error(
                "clean requires normal session discovery and accepts --model and --category filters"
            )
        categories = [k for k, worker in scope.items() if worker in args.models]
        if args.category:
            if not set(args.category).issubset(categories):
                cli.error("category does not match --model")
            categories = args.category
        return clean_command(args, categories)
    args.inventory_interval = 30
    if "qwen3.8" in args.models and args.command != "audit":
        runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
        args.telemetry = live.shared_state_directory(runtime, args.host)
    interactive = not args.json and sys.stdout.isatty() and sys.stdin.isatty()
    watch = not args.once and (
        args.command == "watch" or (args.command == "status" and interactive)
    )
    try:
        if watch and interactive and not args.count:
            reader = Reader(args)
            # Keep key handling and the first paint responsive during background I/O.
            args.interval = 0.2
            return curses.wrapper(
                live.terminal,
                args,
                reader,
                DiskInventory(args),
                dashboard,
            )
        frame, next_disk = 0, 0
        while True:
            if time.monotonic() >= next_disk:
                disk = collect_disk(args)
                next_disk = time.monotonic() + args.inventory_interval
            audit = args.command == "audit"
            data = report(args, disk, {} if audit else collect_live(args))
            if audit:
                output = audit_report(data)
            elif args.command == "verify":
                output = verify_report(data, args.selector)
            if args.json:
                print(json.dumps(data, allow_nan=False), flush=True)
            else:
                if not audit and args.command != "verify":
                    output = lines(data, args.command == "show")[0]
                print(*output, sep="\n", flush=True)
            frame += 1
            if not watch or frame == args.count:
                if data["errors"]:
                    return 2
                if audit and any(w["findings"] for w in data["workers"].values()):
                    return 1
                return int(
                    bool(args.chat)
                    and not any(w["chats"] for w in data["workers"].values())
                )
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 130
