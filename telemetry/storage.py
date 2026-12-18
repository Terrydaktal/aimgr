"""Read NVMe counters and SMART data for local and remote cache reports."""

import json
import shutil
import subprocess
import time
from pathlib import Path


def command_json(args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=4, check=True)
    return json.loads(result.stdout)


def drive_health(cache_root):
    """Read host writes and cached NVMe health, without privileges or chat data."""
    result = {
        "available": False,
        "smart": {"available": False, "reason": "unavailable"},
    }
    try:
        source = command_json(["findmnt", "-J", "-T", str(cache_root), "-o", "SOURCE"])[
            "filesystems"
        ][0]["source"]
        source = source.split("[", 1)[0]
        devices = command_json(
            ["lsblk", "-J", "-s", "-p", "-o", "NAME,TYPE,MODEL", source]
        )["blockdevices"]
        disks = []

        def visit(nodes):
            for node in nodes:
                if node.get("type") == "disk":
                    disks.append(node)
                visit(node.get("children", []))

        visit(devices)
        if len(disks) != 1:
            return {**result, "reason": "filesystem_does_not_map_to_one_disk"}
        device = disks[0]["name"]
        name = Path(device).name
        counters = (Path("/sys/class/block") / name / "stat").read_text().split()
        uptime = float(Path("/proc/uptime").read_text().split()[0])
        result.update(
            available=True,
            device=device,
            model=disks[0].get("model", "").strip(),
            host_read_bytes_since_boot=int(counters[2]) * 512,
            host_written_bytes_since_boot=int(counters[6]) * 512,
            uptime_seconds=uptime,
            boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        )
        if shutil.which("busctl"):
            base = [
                "busctl",
                "--allow-interactive-authorization=no",
                "--json=short",
                "call",
                "org.freedesktop.UDisks2",
            ]
            objects = command_json(
                [
                    *base,
                    "/org/freedesktop/UDisks2",
                    "org.freedesktop.DBus.ObjectManager",
                    "GetManagedObjects",
                ]
            )["data"][0]
            block = objects.get("/org/freedesktop/UDisks2/block_devices/" + name, {})
            drive = (
                block.get("org.freedesktop.UDisks2.Block", {})
                .get("Drive", {})
                .get("data")
            )
            interface = "org.freedesktop.UDisks2.NVMe.Controller"
            props = objects.get(drive, {}).get(interface, {})
            if props:
                attributes = command_json(
                    [*base, drive, interface, "SmartGetAttributes", "a{sv}", "0"]
                )["data"][0]
                updated = props.get("SmartUpdated", {}).get("data", 0)
                result["smart"] = {
                    "available": bool(updated),
                    "source": "udisks2",
                    "updated_at_unix": updated,
                    "age_seconds": max(0, time.time() - updated) if updated else None,
                    "percentage_used": attributes.get("percent_used", {}).get("data"),
                    "lifetime_host_read_bytes": attributes.get(
                        "total_data_read", {}
                    ).get("data"),
                    "lifetime_host_written_bytes": attributes.get(
                        "total_data_written", {}
                    ).get("data"),
                    "available_spare_percent": attributes.get("avail_spare", {}).get(
                        "data"
                    ),
                    "media_errors": attributes.get("media_errors", {}).get("data"),
                    "critical_warnings": props.get("SmartCriticalWarning", {}).get(
                        "data", []
                    ),
                }
        if not result["smart"]["available"] and shutil.which("smartctl"):
            # Nonzero smartctl exit codes can also report an unhealthy drive;
            # parse its JSON health values rather than discarding that evidence.
            proc = subprocess.run(
                ["smartctl", "-a", "-j", device],
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
            smart = json.loads(proc.stdout).get("nvme_smart_health_information_log", {})
            if smart:
                reads = smart.get("data_units_read")
                units = smart.get("data_units_written")
                result["smart"] = {
                    "available": True,
                    "source": "smartctl",
                    "age_seconds": 0,
                    "percentage_used": smart.get("percentage_used"),
                    "lifetime_host_read_bytes": reads * 512_000
                    if isinstance(reads, int)
                    else None,
                    "lifetime_host_written_bytes": units * 512_000
                    if isinstance(units, int)
                    else None,
                    "media_errors": smart.get("media_errors"),
                    "critical_warnings": smart.get("critical_warning"),
                }
            else:
                result["smart"]["reason"] = "permission_denied_or_unsupported"
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        subprocess.SubprocessError,
    ) as error:
        result["reason"] = type(error).__name__
    return result
