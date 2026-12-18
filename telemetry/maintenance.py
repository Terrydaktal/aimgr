"""Bounded operational events and retention for aimgr-managed releases."""

import json
import logging
import re
import shutil
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from worker_layout import directories

LOG = logging.getLogger("aimgr.events")


def open_log(folder, policy):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        folder / "events.jsonl",
        maxBytes=policy["log_mib"] * 2**20,
        backupCount=policy["log_backups"],
        encoding="utf-8",
    )
    LOG.propagate = False
    LOG.setLevel(logging.INFO)
    LOG.addHandler(handler)


def event(worker, operation, *, code=0, elapsed_ms=None, device=None, automatic=False):
    # Only manager-owned labels and counters. Never serialize requests or engine output.
    LOG.info(
        json.dumps(
            {
                "time": int(time.time()),
                "worker": worker,
                "operation": operation,
                "code": code,
                "elapsed_ms": elapsed_ms,
                "device": device,
                "automatic": automatic,
            }
        )
    )


def releases(parent):
    if not parent.is_dir() or parent.is_symlink():
        return []
    return sorted(
        (
            d
            for d in parent.iterdir()
            if re.fullmatch("[0-9a-f]{16}", d.name)
            and not d.is_symlink()
            and d.is_dir()
        ),
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )


def plan(root, config, *, workers_idle, now=None):
    policy = config["retention"]
    cutoff = (time.time() if now is None else now) - max(
        1, policy["grace_days"]
    ) * 86400
    keep = max(2, policy["keep"])
    protected = {
        (root / name).resolve(strict=True)
        for name in ("current", "previous")
        if (root / name).exists()
    }
    if not protected or not (root / "current").is_symlink():
        return []

    def eligible(path):
        return (
            path.stat().st_mtime < cutoff
            and not (path / ".keep").exists()
            and path not in protected
        )

    result = []
    referenced = set()
    retained = {"env": set(), "worker": set()}
    retired = {"env": set(), "worker": set()}
    for index, path in enumerate(releases(root / "releases")):
        marker = path / "registry.json"
        owned = all(
            (path / f).is_file()
            for f in (
                "registry.json",
                "aimgr.service",
                "gateway.py",
                "deploy.py",
                "control.py",
            )
        )
        if owned:
            inventory = json.loads(marker.read_text())
            owned = (
                "workers" in inventory
                and "profiles" in inventory
                and "contract" in inventory
            )
        version = path / "worker-release.json"
        if not version.exists():
            # Keep pre-migration releases eligible for rollback.
            version = path / "vision-release.json"
        split = path / "worker-releases.json"
        remove = (
            owned
            and index >= keep
            and eligible(path)
            and (workers_idle or not (version.exists() or split.exists()))
        )
        if remove:
            result.append(path)
        elif split.exists() and workers_idle:
            for name, ids in json.loads(split.read_text()).items():
                services, runtime = directories(config["drive"], name)
                referenced.add(services / "releases" / ids["worker"])
                referenced.add(runtime / "releases" / ids["env"])
        if version.exists():
            ids = json.loads(version.read_text())
            for field in retained:
                (retired if remove else retained)[field].add(ids[field])
    if workers_idle:
        drive = Path(config["drive"])
        # Old manager releases still reference the original combined bundle.
        for field, parent, marker in (
            ("env", drive / "shared/runtime/python-workers/releases", "ready"),
            ("worker", drive / "shared/services/python-workers/releases", "worker.py"),
        ):
            pins = {(parent.parent / key).resolve() for key in ("current", "previous")}
            for path in releases(parent):
                if (path not in pins and path.name in retired[field] - retained[field]
                        and (path / marker).is_file() and eligible(path)):
                    result.append(path)

        # Worker-only updates have no corresponding manager release. Protect
        # their selected service pairs and every retained service's runtime.
        for name, spec in config["workers"].items():
            if spec["adapter"] != "python":
                continue
            services, runtime = directories(drive, name)
            for base, marker in ((services, "environment"), (runtime, "ready")):
                pins = {(base / key).resolve() for key in ("current", "previous")}
                for index, path in enumerate(releases(base / "releases")):
                    if not (path / marker).is_file():
                        continue
                    if (path not in pins and path not in referenced and index >= keep
                            and (path / "build-manifest.json").is_file() and eligible(path)):
                        result.append(path)
                    elif base == services:
                        referenced.add(runtime / "releases" / (path / marker).read_text().strip())
    return result


def prune(root, config, *, workers_idle):
    for path in plan(root, config, workers_idle=workers_idle):
        shutil.rmtree(path)
        print("Retired aimgr release", path)
