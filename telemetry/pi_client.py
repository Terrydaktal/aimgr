"""Adapt the manager's single loopback feed to the Pi footer's shared files."""

import http.client
import json
import os
import time
from pathlib import Path

SCHEMA = "urn:aimgr:telemetry:v1"
LIMIT = 768 * 1024
FILES = {
    "phases": "request-phases.json",
    "detailed": "request-phases-detailed.json",
    "legacy": "cache-residency.json",
    "v2": "cache-residency-v2.json",
    "coverage": "cache-residency-v3.json",
}
SENSORS = (
    "edge_millicelsius",
    "junction_millicelsius",
    "fan_percent",
    "vram_used_bytes",
    "vram_total_bytes",
    "utilization_percent",
)


def tunnel_path():
    return (
        Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
        / "aimgr-tunnel/ssh"
    )


def managed(directory, host):
    # Other machines and standalone installations retain their own transports.
    sock = tunnel_path()
    return (
        host in ("ai", "lewis@ai")
        and directory.parent == sock.parent.parent / "qwen-radiance-gpu-temperature"
        and (sock.is_socket() or (directory / "aimgr-feed").is_file())
    )


class Publisher:
    def __init__(self, write):
        self.write = write
        self.cache = None
        self.hardware = None
        self.previous = {}

    def changed(self, name, data):
        if data != self.previous.get(name):
            self.write(name, data)
            self.previous[name] = data

    def accept(self, event):
        if not isinstance(event, dict) or event.get("schema") != SCHEMA:
            raise ValueError("Unknown telemetry feed")
        now = time.time_ns() // 1000000
        if "hardware" in event:
            row = event["hardware"]
            self.hardware = None
            if isinstance(row, dict) and all(
                type(row.get(k)) is int for k in SENSORS[:3]
            ):
                values = {k: row.get(k) for k in SENSORS}
                if not all(v is None or type(v) is int for v in values.values()):
                    raise ValueError("Invalid sensor values")
                used, total = values["vram_used_bytes"], values["vram_total_bytes"]
                if (
                    any(not 0 <= row[k] <= 250_000 for k in SENSORS[:2])
                    or not 0 <= row["fan_percent"] <= 100
                    or (
                        values["utilization_percent"] is not None
                        and not 0 <= values["utilization_percent"] <= 100
                    )
                    or (
                        (used is not None or total is not None)
                        and (
                            used is None
                            or total is None
                            or not 0 <= used <= total <= 2**53 - 1
                            or not total
                        )
                    )
                ):
                    raise ValueError("Out of range sensor values")
                self.hardware = dict(
                    schema="urn:qwen-r9700:gpu-temperature:v3",
                    observed_at_ms=now,
                    **values,
                )
                self.write("sample.json", self.hardware)
        if "cache" not in event:
            return
        data = event["cache"]
        if not isinstance(data, dict) or not isinstance(data.get("scheduler"), dict):
            self.cache = None
            return
        if any(v is not None and not isinstance(v, dict) for v in data.values()):
            raise ValueError("Invalid cache sample")
        for key, name in FILES.items():
            if data.get(key) is not None:
                self.changed(name, data[key])
        scheduler = data["scheduler"]
        worker = data.get("worker")
        if (
            self.cache is None
            or scheduler != self.cache.get("scheduler")
            or worker != self.cache.get("worker")
        ):
            for name, version, body in (
                ("scheduler.json", 1, {"scheduler": scheduler}),
                (
                    "scheduler-v2.json",
                    2,
                    {"backend": {"scheduler": scheduler, "worker": worker}},
                ),
            ):
                self.write(
                    name,
                    dict(
                        schema=f"urn:qwen-r9700:scheduler-telemetry:v{version}",
                        observed_at_ms=now,
                        **body,
                    ),
                )
        self.cache = data
        self.write(
            "telemetry-v1.json",
            {
                "schema": "urn:qwen-r9700:telemetry:v1",
                "observed_at_ms": now,
                "scheduler": scheduler,
                "worker": worker,
                "phases": data.get("phases"),
                "cache": data.get("coverage") or data.get("v2"),
                "temperature": self.hardware,
            },
        )


def follow(directory, alive, write, *, tunnel_factory):
    while alive():
        conn = http.client.HTTPConnection("127.0.0.1", 18000, timeout=5)
        try:
            tunnel = tunnel_factory(tunnel_path())
            conn.request("GET", "/v1/manager/telemetry/stream")
            with conn.getresponse() as response:
                if (
                    response.status != 200
                    or response.getheader("Content-Type", "").split(";")[0]
                    != "application/x-ndjson"
                ):
                    raise ValueError("Manager telemetry unavailable")
                if tunnel.poll() is not None:
                    raise OSError("Tunnel replaced")
                write(
                    "aimgr-feed",
                    {"pid": os.getpid(), "transport": "aimgr-tunnel"},
                )
                publisher = Publisher(write)
                last_check = time.monotonic()
                while True:
                    raw = response.readline(LIMIT + 1)
                    if not raw or len(raw) > LIMIT:
                        break
                    if time.monotonic() - last_check >= 1:
                        if not alive():
                            return
                        last_check = time.monotonic()
                    publisher.accept(json.loads(raw))
        except (OSError, http.client.HTTPException, ValueError, RecursionError):
            pass
        finally:
            conn.close()
        time.sleep(1)
