"""One AMD sensor reader. Sample slow diagnostic counters only once per second."""

import time
from pathlib import Path

from .gpu_sampler import HardwareSampler, number, read_bytes


class Sensors:
    def __init__(self, device):
        self.device = Path(device)
        self.sampler = HardwareSampler(self.device.name)
        if self.sampler.device != self.device:
            raise ValueError("GPU path does not match selected PCI device")
        self.monitor = self.sampler.hwmon["edge_c"][0].parent

    def read(self, full):
        row = self.sampler.sample() if full else None
        pm = (read_bytes(self.device / "power/runtime_status", 32) or b"").strip()
        if pm in (b"suspended", b"suspending"):
            return None, row

        def temperature(name):
            path, _ = self.sampler.hwmon[name]
            return number(path, 250000)

        pwm = number(self.monitor / "pwm1")
        limit = number(self.monitor / "pwm1_max")
        fan = (
            (100 * pwm + limit // 2) // limit
            if limit and pwm is not None and pwm <= limit
            else None
        )
        used, total = (
            number(self.device / f"mem_info_vram_{suffix}")
            for suffix in ("used", "total")
        )
        if not total or used is None or used > total:
            used = total = None
        sample = dict(
            observed_at_ms=time.time_ns() // 1000000,
            pci_bdf=self.device.name,
            edge_millicelsius=temperature("edge_c"),
            junction_millicelsius=temperature("junction_c"),
            fan_percent=fan,
            vram_used_bytes=used,
            vram_total_bytes=total,
            utilization_percent=number(self.device / "gpu_busy_percent", 100),
        )
        if row:
            row.update(
                {
                    key: sample[key]
                    for key in ("fan_percent", "vram_used_bytes", "vram_total_bytes")
                }
            )
            sample.update(
                {
                    key: row.get(key)
                    for key in (
                        "gfx_clock_mhz",
                        "memory_clock_mhz",
                        "socket_power_w",
                        "memory_c",
                    )
                }
            )
        return sample, row
