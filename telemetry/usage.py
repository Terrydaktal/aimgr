"""Attribute work to bounded client labels using the existing AMD sensor samples."""

import os
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

MIB = 1024**2


def budget_path():
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    return runtime / "aimgr-worker-peaks.json"


def current_residency(cfg):
    """Sample the same AMD KFD counters as telemetry at the point of admission."""
    from .gpu_sampler import HardwareSampler

    try:
        sampler = HardwareSampler(Path(cfg["gpu"]["sysfs"]).name)
        clients, _ = sampler.clients(time.monotonic())
        return resident(cfg["workers"], clients)
    except (OSError, ValueError, KeyError):
        return {}


def resident(workers, clients, proc=Path("/proc")):
    """Use service cgroups for auxiliary workers and the container process for chat."""
    units = {w.get("gpu_unit", w.get("unit")): n for n, w in workers.items()}
    adapters = {w["adapter"]: n for n, w in workers.items()}
    result = Counter()
    for client in clients or ():
        value = client.get("vram_bytes")
        if type(value) is not int or value <= 0:
            continue
        path = proc / str(client["pid"])
        try:
            group = (path / "cgroup").read_text().strip().split("/")[-1]
            name = units.get(group)
            if not name and group == "container":
                comm = (path / "comm").read_text().strip().lower()
                if comm == "radiance":
                    name = adapters.get("systemd-fleet")
                elif comm.startswith("vllm"):
                    name = adapters.get("radiance-legacy")
        except (OSError, UnicodeError):
            continue
        if name:
            result[name] += value
    return dict(result)


class Usage:
    def __init__(self):
        self.active = Counter()
        self.rows = {}
        self.vram = {}
        self.observed = 0
        self.stamp = time.monotonic()
        self.busy = self.power = None
        self.sampled = 0

    def advance(self):
        now = time.monotonic()
        dt = now - self.stamp
        self.stamp = now
        total = self.active.total()
        if not total:
            return
        for key, count in self.active.items():
            row = self.rows[key]
            part = dt * count / total
            row["gpu_slot_seconds"] += part
            if (
                isinstance(self.power, (float, int))
                and 0 <= self.power < 2000
                and now - self.sampled < 2.5
            ):
                row["estimated_wh"] = (
                    row.get("estimated_wh", 0) + part * self.power / 3600
                )
            if self.busy is not None and now - self.sampled < 2.5:
                row["estimated_gpu_busy_seconds"] += part * self.busy / 100
                row["sampled_seconds"] += part
            if now - self.observed < 2.5 and key[0] in self.vram:
                row["peak_worker_vram_bytes"] = max(
                    row.get("peak_worker_vram_bytes", 0), self.vram[key[0]]
                )

    def sample(self, hardware, vram):
        self.advance()
        self.power = (hardware or {}).get("socket_power_w")
        self.busy = (hardware or {}).get("utilization_percent")
        self.sampled = time.monotonic()
        if vram is not None:
            self.vram = vram
            self.observed = self.sampled
            for key in self.active:
                if key[0] in vram:
                    row = self.rows[key]
                    row["peak_worker_vram_bytes"] = max(
                        row.get("peak_worker_vram_bytes", 0), vram[key[0]]
                    )

    @contextmanager
    def request(self, name, label, device):
        key = (name, label)
        row = self.rows.setdefault(
            key,
            {
                "requests": 0,
                "gpu_requests": 0,
                "gpu_slot_seconds": 0.0,
                "estimated_gpu_busy_seconds": 0.0,
                "sampled_seconds": 0.0,
                "cpu_request_seconds": 0.0,
            },
        )
        row["requests"] += 1
        start = time.monotonic()
        if device == "gpu":
            self.advance()
            row["gpu_requests"] += 1
            self.active[key] += 1
        try:
            yield
        finally:
            if device == "gpu":
                self.advance()
                self.active[key] -= 1
                if not self.active[key]:
                    del self.active[key]
            else:
                row["cpu_request_seconds"] += time.monotonic() - start

    def rates(self, worker, sample):
        # Engine counters are shared by all concurrent chat requests.
        for field in ("prefill_tps", "decode_tps", "draft_accept", "prefix_hit_rate"):
            if field == "draft_accept" and not (sample or {}).get("decode_tps"):
                continue
            rate = (sample or {}).get(field)
            if type(rate) in (float, int) and (
                0 <= rate <= 1
                if field in ("draft_accept", "prefix_hit_rate")
                else 0 < rate < 1e9
            ):
                row = self.rows.setdefault((worker, "engine"), {})
                row[field + "_sum"] = row.get(field + "_sum", 0) + rate
                row[field + "_samples"] = row.get(field + "_samples", 0) + 1

    def report(self, names):
        self.advance()
        result = {}
        for (worker, label), row in self.rows.items():
            if worker in names:
                result.setdefault(label, {})[worker] = {
                    k: round(v, 6) if isinstance(v, float) else v
                    for k, v in row.items()
                }
        return result


def budgets(workers, peaks):
    """Reserve peak plus 12.5% for variable batches. Resident chat has its own KV reserve."""
    return {
        n: max(
            w["budget_mib"],
            (peaks.get(n, 0) * (8 if w.get("kind") == "chat" else 9) + 8 * MIB - 1)
            // (8 * MIB),
        )
        for n, w in workers.items()
        if w.get("budget_mib")
    }


def read_peaks(workers, path):
    import json

    try:
        data = json.loads(path.read_text())
        return {
            n: row["bytes"]
            for n, row in data.items()
            if n in workers
            and row["model"] == workers[n]["model"]
            and type(row["bytes"]) is int
            and row["bytes"] > 0
        }
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {}
