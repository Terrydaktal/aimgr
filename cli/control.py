#!/usr/bin/env python3
"""Local client for the private aimgr control socket. Only JSON goes over SSH."""

import argparse
import json
import os
import socket
import sys
from pathlib import Path


def control_path():
    return (
        Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
        / "aimgr/control.sock"
    )


def overview(report):
    gpu = report["gpu"]
    if gpu:
        print(
            f"R9700   {gpu['used_mib'] / 1024:.1f} / {gpu['total_mib'] / 1024:.1f} GiB used    {gpu['headroom_mib'] / 1024:.1f} GiB headroom"
        )
    print(
        f"{'Worker':12}{'State':14}{'Device':9}{'Active':>7}{'Queued':>8}{'Requests':>10}{'Idle stop':>12}  Progress / reason"
    )
    for name, row in report["workers"].items():
        idle = (
            str(row["idle_remaining_seconds"]) + "s"
            if "idle_remaining_seconds" in row
            else "-"
        )
        device = "-" if row["state"] in ("offline", "failed") else row["device"]
        detail = row.get("stage") or row.get("reason") or ""
        if "stage_elapsed_seconds" in row:
            detail += f" ({row['stage_elapsed_seconds']}s since start)"
        print(
            f"{name:12}{row['state']:14}{device:9}{row['active']:7}{row['queued']:8}{row['requests']:10}{idle:>12}  {detail}".rstrip()
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "doctor",
            "models",
            "storage",
            "releases",
            "logs",
            "benchmark",
            "gpu",
            "jobs",
            "history",
            "current",
            "status",
            "overview",
            "health",
            "metrics",
            "usage",
            "telemetry",
            "start",
            "load",
            "stop",
            "unload",
            "drain",
            "resume",
            "flush",
            "request",
        ),
    )
    parser.add_argument("target", nargs="?", default="all")
    parser.add_argument("--if-free", action="store_true")
    parser.add_argument(
        "--device",
        choices=("auto", "gpu", "cpu"),
        help="Worker start policy (default: auto)",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    try:
        payload = (
            sys.stdin.buffer.read(4096)
            if args.action == "request"
            else json.dumps(vars(args)).encode()
        )
        request = json.loads(payload)
        if isinstance(request, dict) and request.get("action") in (
            "models",
            "releases",
            "doctor",
            "storage",
            "logs",
            "benchmark",
        ):
            from inspect_host import report

            result = report(
                request["action"],
                request.get("target", "all"),
                min(500, max(1, int(request.get("limit", 20)))),
            )
            print(json.dumps(result, indent=None if args.action == "request" else 2))
            return int(request["action"] == "doctor" and not result["ok"])
        if isinstance(request, dict) and request.get("action") == "gpu":
            payload = json.dumps(dict(request, action="overview")).encode()
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(2300)
            client.connect(str(control_path()))
            client.sendall(payload + b"\n")
            data = json.loads(client.makefile("rb").readline(262144))
        if data.get("error"):
            print(data["error"], file=sys.stderr)
        if data.get("report") is not None:
            if args.action == "overview":
                overview(data["report"])
            else:
                print(json.dumps(data["report"]))
        return data["code"]
    except (OSError, ValueError, KeyError) as exc:
        print(f"aimgr manager unavailable: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
