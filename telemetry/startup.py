"""Bounded model preparation and lifecycle timing. Never retain worker log lines."""

import asyncio
import datetime
import os
import re
import subprocess
import time
from pathlib import Path
from residency import available_mib, MIB

STAGES = (
    ("vllm_import", "[api_utils.py:"),
    ("engine_initialisation", "Initializing a V1 LLM engine"),
    ("weight_reader", "Filesystem type for checkpoints"),
    ("model_ready", "Model loading took"),
    ("compile_cache", "Directly load AOT compilation"),
    ("graphs_ready", "Graph capturing finished"),
    ("api_ready", "Application startup complete"),
    ("placement", "placement: 'token_embd.weight'"),
    ("weights_ready", "weights, "),
    ("kv_ready", "kv tiers:"),
)
DURATIONS = (
    ("weight_reads", "Loading weights took "),
    ("model_loading", "Model loading took .*? memory and "),
    ("graph_capture", "Graph capturing finished in "),
    ("engine_initialisation", "init engine .* took "),
)


def parse(lines):
    result = {}
    first = None
    for line in lines:
        try:
            token, _, msg = line.partition(" ")
            if not token.endswith("Z"):
                continue
            stamp = datetime.datetime.fromisoformat(token).timestamp()
        except (ValueError, OverflowError):
            continue
        if first is None:
            first = stamp
        for key, needle in STAGES:
            if needle in msg:
                result.setdefault(key + "_at_ms", round(1000 * (stamp - first)))
        for key, pattern in DURATIONS:
            match = re.search(pattern + r"([0-9]+(?:\.[0-9]+)?)\s*s", msg)
            if match:
                result[key + "_ms"] = result.get(key + "_ms", 0) + round(
                    float(match[1]) * 1000
                )
    return result


def phases(container, started):
    try:
        cmd = [
            "podman",
            "logs",
            "--since",
            str(int(started)),
            "--timestamps",
            "--tail",
            "1024",
            container,
        ]
        p = subprocess.run(
            cmd, timeout=5, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        if p.returncode:
            return {}
        return parse(p.stdout.decode(errors="replace").splitlines())
    except (OSError, subprocess.TimeoutExpired, ValueError, OverflowError):
        return {}


def warm(paths, stop, limit_mib):
    # Linux WILLNEED is only a hint. Bound the read-ahead and leave at least
    # 12 GiB available for the operating system and other workers.
    total = 0
    for path in paths:
        if stop.is_set():
            break
        try:
            with path.open("rb") as f:
                size = os.fstat(f.fileno()).st_size
                for offset in range(0, size, 8 * MIB):
                    if (
                        stop.is_set()
                        or total >= limit_mib * MIB
                        or available_mib() < 12288
                    ):
                        return total
                    amount = min(8 * MIB, size - offset, limit_mib * MIB - total)
                    os.posix_fadvise(f.fileno(), offset, amount, os.POSIX_FADV_WILLNEED)
                    total += amount
        except OSError:
            continue
    return total


def weights(cfg, name):
    if name == cfg["legacy"]:
        root = Path(cfg["drive"]) / "llm/qwen/models"
        return [
            p
            for directory in cfg.get("read_ahead", {}).get(name, [])
            for p in sorted((root / directory).glob("*.safetensors"))
            if not p.is_symlink()
        ]
    # The native RAD loader uses direct I/O. Warming Linux's page cache for
    # that 40 GiB file only displaces other models.
    model = cfg["workers"][name].get("model_dir")
    if not model:
        return []
    return sorted(
        p
        for p in Path(model).glob("*")
        if not p.is_symlink()
        and p.suffix in (".onnx", ".bin", ".pt", ".pth", ".safetensors")
    )


class Startup:
    def __init__(self, m):
        self.m = m
        self.last = {}
        self.hints = {}
        self.pending = {}
        self.serial = asyncio.Lock()

    def prefetch(self, name):
        if not self.m.cfg.get("watch_systemd") or name in self.pending:
            return
        if name == self.m.fleet:
            return
        stop = asyncio.Event()
        self.pending[name] = stop

        async def run():
            try:
                async with self.serial:
                    start = time.monotonic()
                    paths = await asyncio.to_thread(weights, self.m.cfg, name)
                    limit = 22000 if name == self.m.legacy else 1024
                    count = await asyncio.to_thread(warm, paths, stop, limit)
                    self.hints[name] = dict(
                        hinted_mib=round(count / MIB),
                        elapsed_ms=round(1000 * (time.monotonic() - start)),
                    )
            finally:
                self.pending.pop(name, None)

        self.spawn(run())

    def spawn(self, coro):
        task = asyncio.create_task(coro)
        self.m.scheduler.tasks.add(task)
        task.add_done_callback(self.m.scheduler.tasks.discard)

    def finished(self, name, started):
        if name in self.pending:
            self.pending[name].set()
        if not self.m.cfg.get("watch_systemd") or name not in (
            self.m.legacy,
            self.m.fleet,
        ):
            return
        container = (
            self.m.cfg["contract"]["container"]
            if name == self.m.legacy
            else self.m.cfg["profiles"][name]["container"]
        )

        async def collect():
            data = await asyncio.to_thread(phases, container, started)
            if data:
                self.last[name] = dict(timestamp=int(started), **data)
                self.m.scheduler.residency.dirty = True
                self.m.events.publish("startup", worker=name, phases=data)

        self.spawn(collect())
