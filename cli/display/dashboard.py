"""Human readable operational views. Structured output uses the same reports."""

import json
import sys
import time


def display(action, data, raw=False):
    if raw:
        print(json.dumps(data))
    elif action == "doctor":
        for key, row in data["checks"].items():
            detail = row["detail"]
            if isinstance(detail, dict):
                detail = (
                    f"{detail['state']}  {detail['engine_version']}  {detail['build']}"
                )
            print(f"{'OK' if row['ok'] else 'FAIL':5} {key:16} {detail}")
    elif action == "models":
        for name, row in data.items():
            print(
                f"{name:14} {row['bytes'] / 2**30:7.3f} GiB  {row['model']}  {row.get('build', '')}  {row['path']}"
            )
    elif action == "storage":
        for path, size in data.items():
            print(f"{size / 2**30:10.3f} GiB  {path}")
    elif action == "jobs":
        if not data:
            print("No active or queued jobs")
        for j in data:
            eta = j["estimated_remaining_seconds"]
            print(
                f"#{j['id']}  {j['worker']:10} {j['application']:12} {j['phase']:22} {j['seconds']}s"
                + (f"  ~{eta}s left" if eta else "")
            )
    elif action == "gpu":
        gpu = data["gpu"]
        if gpu:
            print(
                f"GPU  {gpu['used_mib']:,} / {gpu['total_mib']:,} MiB   {gpu['free_mib']:,} MiB free   {gpu['headroom_mib']:,} MiB reserved"
            )
        print(
            f"{'Worker':12} {'State':12} {'Device':7} {'VRAM MiB':>10} {'Budget MiB':>11}  Placement"
        )
        for n, r in data["workers"].items():
            resident = r.get("resident_gpu_bytes")
            memory = f"{resident / 2**20:,.0f}" if resident else "-"
            device = "-" if r["state"] in ("offline", "failed") else r["device"]
            reason = r.get("reason") or r.get("gpu_policy", "")
            if r.get("executing_gpu"):
                reason = "Running · " + reason
            print(
                f"{n:12} {r['state']:12} {device:7} {memory:>10} {r.get('effective_budget_mib', '-'):>11}  {reason} {r.get('workload') or ''}".rstrip()
            )
    elif action == "logs":
        for row in data:
            print(
                time.strftime("%F %T", time.localtime(row["time"])),
                row["worker"],
                row["operation"],
                row["code"],
                row.get("elapsed_ms"),
                "ms",
            )
    else:
        print(json.dumps(data, indent=2))


def watch(get, overview, once, interval):
    while True:
        report = get("overview")
        jobs = get("jobs")
        if sys.stdout.isatty() and not once:
            print("\033[2J\033[H", end="")
        overview(report)
        display("jobs", jobs)
        if once or not sys.stdout.isatty():
            return
        time.sleep(interval)
