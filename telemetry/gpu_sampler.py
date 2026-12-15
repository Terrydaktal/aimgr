"""Record hardware evidence for the serving GPU independently of the inference worker."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import stat
import struct
import sys
import time
from itertools import islice
from pathlib import Path

SCHEMA = "urn:coherence:gpu-hardware-sample:v1"
BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-1][0-9a-f]\.[0-7]\Z")
ROLL_BYTES = 32 * 1024**2

# Linux drivers/gpu/drm/amd/include/kgd_pp_interface.h, gpu_metrics_v1_3.
# Kernel structs use native byte order. A new revision must be validated independently.
# The driver initializes unavailable fields to all ones.
FIELDS_V13 = {
    "edge_c": (4, "H"),
    "junction_c": (6, "H"),
    "memory_c": (8, "H"),
    "gfx_busy_percent": (16, "H"),
    "memory_busy_percent": (18, "H"),
    "socket_power_w": (22, "H"),
    "gfx_clock_mhz": (54, "H"),
    "memory_clock_mhz": (58, "H"),
    "soc_clock_mhz": (56, "H"),
    "throttle_status": (68, "I"),
    "indep_throttle_status": (112, "Q"),
}


def read_bytes(path, limit):
    try:
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
        return data if len(data) <= limit else None
    except OSError:
        return None


def number(path, maximum=2**64 - 1):
    data = read_bytes(path, 32)
    if data and data.strip().isdigit():
        value = int(data)
        if value <= maximum:
            return value
    return None


def metrics(raw):
    fields = dict.fromkeys(FIELDS_V13)
    revision = None
    if raw and len(raw) >= 4:
        size, major, minor = struct.unpack_from("=HBB", raw)
        revision = f"{major}.{minor}"
        if (size, major, minor, len(raw)) == (120, 1, 3, 120):
            for name, (offset, fmt) in FIELDS_V13.items():
                (value,) = struct.unpack_from("=" + fmt, raw, offset)
                if value < (1 << (8 * struct.calcsize(fmt))) - 1:
                    fields[name] = value
    return {"metrics_revision": revision, **fields}


def active_clock(path):
    raw = read_bytes(path, 2048)
    match = re.search(
        rb"^\d+:[ \t]*(\d+)[ \t]*MHz[ \t]*\*[ \t]*$",
        raw or b"",
        re.MULTILINE | re.IGNORECASE,
    )
    return int(match[1]) if match else None


def bounded_entries(directory, limit):
    try:
        with os.scandir(directory) as entries:
            names = list(islice((entry.name for entry in entries), limit + 1))
    except OSError:
        return [], False
    return names[:limit], len(names) <= limit


def hwmon_fields(device):
    paths = {}
    for directory in sorted((device / "hwmon").glob("hwmon*")):
        if (read_bytes(directory / "name", 32) or b"").strip() != b"amdgpu":
            continue
        for prefix, names, divisor in (
            (
                "temp",
                {b"edge": "edge_c", b"junction": "junction_c", b"mem": "memory_c"},
                1000,
            ),
            (
                "freq",
                {b"sclk": "gfx_clock_mhz", b"mclk": "memory_clock_mhz"},
                1_000_000,
            ),
        ):
            for label in directory.glob(f"{prefix}*_label"):
                name = names.get((read_bytes(label, 32) or b"").strip())
                if name:
                    paths[name] = (
                        label.with_name(label.name.replace("_label", "_input")),
                        divisor,
                    )
        paths["socket_power_w"] = directory / "power1_average", 1_000_000
        paths["power_cap_w"] = directory / "power1_cap", 1_000_000
        break
    return paths


def kfd_device(kfd, bdf):
    domain, bus, slot, function = (int(part, 16) for part in re.split(r"[:.]", bdf))
    location = (bus << 8) | (slot << 3) | function
    nodes = kfd / "topology/nodes"
    for node in bounded_entries(nodes, 256)[0]:
        device = nodes / node
        data = read_bytes(device / "properties", 16384)
        gpu_id = number(device / "gpu_id")
        if not data or not gpu_id:
            continue
        pairs = dict(re.findall(rb"^(location_id|domain) (\d+)$", data, re.MULTILINE))
        if (
            pairs.get(b"location_id") == str(location).encode()
            and pairs.get(b"domain") == str(domain).encode()
        ):
            return gpu_id
    return None


def drm_counters(proc, bdf, previous, current, now):
    """Query DRM descriptors of KFD compute processes, deduplicating dup'd FDs."""
    clients = {}
    fds, complete = bounded_entries(proc / "fd", 256)
    for fd in fds:
        try:
            target = os.readlink(proc / "fd" / fd)
        except FileNotFoundError:  # raced a close
            continue
        except OSError:
            complete = False
            continue
        if not re.fullmatch(r"/dev/dri/(card|renderD)\d+", target):
            continue
        info = read_bytes(proc / "fdinfo" / fd, 16384)
        if info is None:
            complete = False
            continue
        if not re.search(
            rb"^drm-pdev:\s*" + re.escape(bdf.encode()) + rb"$", info, re.MULTILINE
        ):
            continue
        match = re.search(rb"^drm-client-id:[ \t]+([0-9]{1,20})$", info, re.MULTILINE)
        if not match:
            complete = False
            continue
        client_id = int(match[1])
        if client_id in clients:
            continue
        engines = {
            name.decode(): int(value)
            for name, value in re.findall(
                rb"^drm-engine-([a-z0-9_-]{1,32}):[ \t]+([0-9]{1,20}) ns$",
                info,
                re.MULTILINE,
            )
        }
        key = (int(proc.name), client_id)
        entry = {"client_id": client_id, "engine_ns": engines or None}
        if engines:
            prior = previous.get(key)
            if prior:
                old_time, old = prior
                entry["engine_delta_ns"] = {
                    name: value - old[name]
                    for name, value in engines.items()
                    if name in old and value >= old[name]
                }
                entry["delta_window_ns"] = now - old_time
            current[key] = now, engines
        clients[client_id] = entry
    return sorted(clients.values(), key=lambda item: item["client_id"]), complete


class HardwareSampler:
    def __init__(self, bdf, *, sysfs=Path("/sys"), proc=Path("/proc")):
        if not BDF.fullmatch(bdf):
            raise ValueError("expected a hexadecimal PCI domain:bus:slot.function")
        self.bdf = bdf
        self.device = sysfs / "bus/pci/devices" / bdf
        if (read_bytes(self.device / "vendor", 16) or b"").strip() != b"0x1002":
            raise ValueError(f"{bdf} is unavailable or is not an AMD PCI device")
        self.hwmon = hwmon_fields(self.device)
        self.kfd = sysfs / "class/kfd/kfd"
        self.gpu_id = kfd_device(self.kfd, bdf)
        self.proc = proc
        self.previous = {}
        self.clock_id = hashlib.sha256(
            (proc / "sys/kernel/random/boot_id").read_bytes()
        ).hexdigest()

    def clients(self, now):
        if self.gpu_id is None:
            return None, False
        directory = self.kfd / "proc"
        pids, complete = bounded_entries(directory, 64)
        if not pids and not complete:
            return None, False
        clients, current = [], {}
        for pid in sorted(pids):
            if not pid.isdecimal():
                continue
            root = directory / pid
            vram = root / f"vram_{self.gpu_id}"
            try:
                vram.stat()
            except FileNotFoundError:
                continue
            except OSError:
                complete = False
                continue
            queues, all_queues = bounded_entries(root / "queues", 256)
            ids = [number(root / "queues" / name / "gpuid") for name in queues]
            drm, fds_complete = drm_counters(
                self.proc / pid, self.bdf, self.previous, current, now
            )
            clients.append(
                {
                    "pid": int(pid),
                    "vram_bytes": number(vram),
                    "evicted_ms": number(root / f"stats_{self.gpu_id}/evicted_ms"),
                    **{
                        key: number(root / f"counters_{self.gpu_id}" / key)
                        for key in ("faults", "page_in", "page_out")
                    },
                    "queues": ids.count(self.gpu_id)
                    if all_queues and None not in ids
                    else None,
                    "drm": drm,
                    "drm_scan_complete": fds_complete,
                }
            )
        self.previous = current
        return clients, complete

    def sample(self):
        now = time.monotonic_ns()
        wall = time.time_ns() // 1_000_000
        pm = (read_bytes(self.device / "power/runtime_status", 32) or b"").strip()
        # Reading sensors can wake a runtime-suspended dGPU, disturbing idle power.
        awake = pm not in (b"suspended", b"suspending")
        data = metrics(read_bytes(self.device / "gpu_metrics", 4096) if awake else None)
        # Query negotiated PCI config. The R9700 firmware metric and PCI config
        # can report different rates for the same link.
        speed = read_bytes(self.device / "current_link_speed", 64) if awake else None
        link = re.fullmatch(rb"(\d+(?:\.\d+)?) GT/s(?: PCIe)?", (speed or b"").strip())
        data["pcie_link_gt_s"] = float(link[1]) if link else None
        data["pcie_link_width"] = (
            number(self.device / "current_link_width", 64) if awake else None
        )
        data["power_cap_w"] = None
        data["fabric_clock_mhz"] = (
            active_clock(self.device / "pp_dpm_fclk") if awake else None
        )
        if awake:
            for name, (path, divisor) in self.hwmon.items():
                if data.get(name) is None:
                    value = number(path)
                    data[name] = value / divisor if value is not None else None
            if data["gfx_busy_percent"] is None:
                data["gfx_busy_percent"] = number(self.device / "gpu_busy_percent", 100)
            if data["memory_busy_percent"] is None:
                data["memory_busy_percent"] = number(
                    self.device / "mem_busy_percent", 100
                )
        clients, complete = self.clients(now) if awake else (None, False)
        return {
            "schema": SCHEMA,
            "clock_id": self.clock_id,
            "pci_bdf": self.bdf,
            "observed_at_ms": wall,
            "monotonic_ns": now,
            **data,
            "runtime_pm_state": pm.decode()
            if pm
            in (b"active", b"suspending", b"suspended", b"resuming", b"unsupported")
            else None,
            "kfd_clients": clients,
            "kfd_scan_complete": complete,
            "sample_duration_ms": round((time.monotonic_ns() - now) / 1e6, 3),
        }


def private_file(path):
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags, 0o600)
    meta = os.fstat(fd)
    if (
        not stat.S_ISREG(meta.st_mode)
        or meta.st_uid != os.geteuid()
        or meta.st_mode & 0o077
        or meta.st_nlink != 1
    ):
        os.close(fd)
        raise ValueError(f"expected an owner-only regular file: {path}")
    return os.fdopen(fd, "ab", buffering=0)


def append_sample(path, sample, max_bytes=ROLL_BYTES):
    payload = (
        json.dumps(sample, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    )
    if len(payload) > max_bytes:
        raise ValueError("GPU sample exceeds the file size limit")
    with private_file(path) as stream:
        if os.fstat(stream.fileno()).st_size + len(payload) <= max_bytes:
            stream.write(payload)
            return
    path.replace(path.with_name(path.name + ".1"))
    with private_file(path) as stream:
        stream.write(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pci-bdf", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="seconds between samples (0.25 to 60)",
    )
    parser.add_argument("--once", action="store_true", help="write one sample and exit")
    args = parser.parse_args()
    if not 0.25 <= args.interval <= 60:
        parser.error("interval must be between 0.25 and 60 seconds")
    try:
        with private_file(args.output.with_name(args.output.name + ".lock")) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            sampler = HardwareSampler(args.pci_bdf)
            while True:
                started = time.monotonic()
                append_sample(args.output, sampler.sample())
                if args.once:
                    return 0
                time.sleep(max(0, args.interval - (time.monotonic() - started)))
    except (ValueError, OSError) as error:
        parser.exit(1, f"GPU sampler: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
