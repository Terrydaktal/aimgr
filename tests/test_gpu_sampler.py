import hashlib
import json
import os
import struct

import pytest

from telemetry import gpu_sampler as hardware

BDF = "0000:0d:00.0"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)


def hardware_tree(tmp_path):
    sysfs, proc = tmp_path / "sys", tmp_path / "proc"
    device = sysfs / "bus/pci/devices" / BDF
    write(device / "vendor", "0x1002\n")
    write(proc / "sys/kernel/random/boot_id", "boot\n")
    return sysfs, proc, device


def test_gpu_metrics_abi():
    blob = bytearray([255] * 120)
    struct.pack_into("=HBB", blob, 0, len(blob), 1, 3)
    for offset, fmt, value in [
        (4, "H", 60),
        (6, "H", 90),
        (8, "H", 70),
        (16, "H", 95),
        (18, "H", 80),
        (22, "H", 280),
        (54, "H", 2300),
        (56, "H", 1500),
        (58, "H", 1250),
        (68, "I", 2),
        (74, "H", 16),
        (76, "H", 320),
        (112, "Q", 1 << 36),
    ]:
        struct.pack_into("=" + fmt, blob, offset, value)
    assert hardware.metrics(blob) == {
        "metrics_revision": "1.3",
        "edge_c": 60,
        "junction_c": 90,
        "memory_c": 70,
        "gfx_busy_percent": 95,
        "memory_busy_percent": 80,
        "socket_power_w": 280,
        "gfx_clock_mhz": 2300,
        "soc_clock_mhz": 1500,
        "memory_clock_mhz": 1250,
        "throttle_status": 2,
        "indep_throttle_status": 1 << 36,
    }
    struct.pack_into("=Q", blob, 112, 2**64 - 1)
    assert hardware.metrics(blob)["indep_throttle_status"] is None
    assert hardware.metrics(blob[:-1])["throttle_status"] is None
    blob[3] = 4
    assert hardware.metrics(blob)["gfx_clock_mhz"] is None


def test_fallback_and_sleeping_device(tmp_path):
    sysfs, proc, device = hardware_tree(tmp_path)
    mon = device / "hwmon/hwmon7"
    for name, value in [
        ("name", "amdgpu"),
        ("temp3_label", "junction"),
        ("temp3_input", "71250"),
        ("freq2_label", "sclk"),
        ("freq2_input", "1389000000"),
        ("power1_cap", "300000000"),
    ]:
        write(mon / name, value)
    write(device / "pp_dpm_fclk", "0: 313Mhz\n1: 582Mhz *\n2: 2400Mhz\n")
    write(device / "gpu_busy_percent", "62")
    write(device / "current_link_speed", "32.0 GT/s PCIe\n")
    write(device / "current_link_width", "16")
    sampler = hardware.HardwareSampler(BDF, sysfs=sysfs, proc=proc)
    row = sampler.sample()
    assert row["clock_id"] == hashlib.sha256(b"boot\n").hexdigest()
    assert row["gfx_clock_mhz"] == 1389 and row["junction_c"] == 71.25
    assert row["pcie_link_gt_s"] == 32.0 and row["pcie_link_width"] == 16
    assert row["power_cap_w"] == 300 and row["fabric_clock_mhz"] == 582
    assert row["gfx_busy_percent"] == 62 and row["memory_busy_percent"] is None
    assert row["indep_throttle_status"] is None
    assert row["kfd_clients"] is None and row["kfd_scan_complete"] is False
    write(device / "power/runtime_status", "suspended")
    suspended = sampler.sample()
    assert suspended["gfx_clock_mhz"] is None and suspended["fabric_clock_mhz"] is None
    assert suspended["runtime_pm_state"] == "suspended"


def test_kfd_device_and_drm_deltas(tmp_path):
    sysfs, proc, _ = hardware_tree(tmp_path)
    kfd = sysfs / "class/kfd/kfd"
    for node, loc, gpu_id in [(0, 0, 0), (1, 3328, 51639), (2, 3336, 778)]:
        node_path = kfd / "topology/nodes" / str(node)
        write(node_path / "properties", f"domain 0\nlocation_id {loc}\n")
        write(node_path / "gpu_id", str(gpu_id))
    root = kfd / "proc/123"
    write(kfd / "proc/494/vram_778", "134217728")
    write(root / "vram_51639", "0")
    write(root / "stats_51639/evicted_ms", "30")
    write(root / "counters_51639/page_in", "4")
    write(root / "queues/1/gpuid", "51639")
    write(root / "queues/2/gpuid", "778")
    for fd in (3, 4, 5):
        link = proc / "123/fd" / str(fd)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to("/dev/dri/renderD128")

    def fdinfo(fd, engine_ns=None, bdf=BDF):
        text = f"drm-pdev:\t{bdf}\ndrm-client-id:\t957\n"
        if engine_ns is not None:
            text += f"drm-engine-compute:\t{engine_ns} ns\n"
        write(proc / "123/fdinfo" / str(fd), text)

    fdinfo(3, 41328)
    fdinfo(4, 41328)
    fdinfo(5, 192, bdf="0000:0d:01.0")
    sampler = hardware.HardwareSampler(BDF, sysfs=sysfs, proc=proc)
    first, complete = sampler.clients(1_000_000)
    assert complete and len(first) == 1
    client = first[0]
    assert client["queues"] == 1 and client["vram_bytes"] == 0
    assert (
        client["page_in"] == 4
        and client["faults"] is None
        and client["evicted_ms"] == 30
    )
    assert client["drm"] == [{"client_id": 957, "engine_ns": {"compute": 41328}}]
    fdinfo(3, 41428)
    fdinfo(4, 41428)
    second, _ = sampler.clients(2_000_000)
    drm = second[0]["drm"][0]
    assert (
        drm["engine_delta_ns"] == {"compute": 100}
        and drm["delta_window_ns"] == 1_000_000
    )
    fdinfo(3)
    fdinfo(4)
    assert sampler.clients(3_000_000)[0][0]["drm"][0]["engine_ns"] is None


def test_sample_rotation_keeps_two_generations(tmp_path):
    path = tmp_path / "hardware.jsonl"
    for value in (1, 2, 3):
        hardware.append_sample(path, {"count": value}, max_bytes=15)
    assert json.loads(path.read_bytes()) == {"count": 3}
    assert json.loads((tmp_path / "hardware.jsonl.1").read_bytes()) == {"count": 2}
    assert path.stat().st_mode & 0o777 == 0o600
    symlink = tmp_path / "symlink"
    symlink.symlink_to(path)
    with pytest.raises(OSError):
        hardware.append_sample(symlink, {"value": 0})
    os.chmod(path, 0o644)
    with pytest.raises(ValueError, match="owner-only"):
        hardware.append_sample(path, {"value": 0})
