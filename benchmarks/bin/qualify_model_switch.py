"""Run on the AI host. Explicitly switch an idle Qwen4 to 3.8 and restore it.
Drops warm state. Use only in a quiet window. Never records prompt text.
"""

import argparse
import collections
import http.client
import json
from pathlib import Path
import re
import subprocess
import time

ROOT = Path.home() / ".local/share/aimgr/current"
CONTROL = ROOT / "control.py"


def get(path):
    c = http.client.HTTPConnection("127.0.0.1", 18000, timeout=5)
    try:
        c.request("GET", "/v1/" + path)
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"{path} returned HTTP {r.status}")
        return json.loads(r.read())
    finally:
        c.close()


def quiet():
    metrics = json.loads(subprocess.check_output([CONTROL, "metrics"], timeout=6))
    return not (
        metrics["transition"]
        or metrics["draining"]
        or metrics["jobs"]
        or metrics["handover"]["return_worker"]
        or metrics["handover"]["waiting_chat"]
        or metrics["frame_cache"]["leases"]
        or any(w["active"] or w.get("queued") for w in metrics["workers"].values())
        or get("manager/scheduling/reservations")["reservations"]
    )


def start(name):
    t = time.monotonic()
    result = subprocess.run([CONTROL, "start", name], capture_output=True, timeout=2100)
    print(name, "start", result.returncode, round(time.monotonic() - t, 2), flush=True)
    if result.returncode:
        print(result.stderr.decode(errors="replace")[-500:], flush=True)
    result.check_returncode()


def summarize(container):
    logs = subprocess.run(
        ["podman", "logs", "--timestamps", container],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=30,
    )
    if logs.returncode:
        return
    counts = collections.Counter()
    for line in logs.stdout.decode(errors="replace").splitlines():
        for pattern in (
            "loading model weights",
            "loading safetensors",
            "loading weights",
            "weights took",
            "model loading took",
            "compil",
            "graph captur",
            "capturing",
            "engine core",
            "initializ",
            "warmup",
            "application startup",
            "starting api",
            "kernel cache",
            "jit build",
        ):
            if pattern in line.lower():
                counts[pattern] += 1
                if counts[pattern] <= 3:
                    stamp = re.search(r"\d\d:\d\d:\d\d\.\d+", line)
                    print(
                        stamp[0][:12] if stamp else "-",
                        pattern,
                        re.findall(r"[0-9.]+\s*(?:seconds|secs|s\b|GiB)", line)[:4],
                    )
                break
    print(dict(counts), flush=True)


def check_reader(container, reader, probe):
    """Run the supplied comparison as a separate process with private scratch."""
    code = """
import json,sys,tempfile,runpy
from pathlib import Path
candidate, probe=json.load(sys.stdin)
with tempfile.TemporaryDirectory() as root:
    target=Path(root)/"candidate.py"
    target.write_text(candidate)
    check=Path(root)/"compare.py"
    check.write_text(probe)
    sys.argv=[str(check),"/patches/radiance_cache.py",str(target),"/cache/snapshots"]
    runpy.run_path(str(check),run_name="__main__")
"""
    subprocess.run(
        ["podman", "exec", "-i", container, "/opt/vllm/bin/python", "-c", code],
        input=json.dumps([reader.read_text(), probe.read_text()]),
        text=True,
        timeout=90,
        check=True,
    )


def test(reader=None):
    config = json.loads((ROOT / "registry.json").read_text())
    for i in range(3):
        q = get("chat/stats")
        if (
            not quiet()
            or get("manager/workers/qwen4")["state"] != "ready"
            or any(q[k] for k in ("in_flight", "running", "waiting", "requests"))
        ):
            raise RuntimeError("Not idle")
        if i < 2:
            time.sleep(3)
    print("idle confirmed", time.strftime("%H:%M:%S"), flush=True)
    try:
        start("qwen38")
        summarize(config["contract"]["container"])
        if reader:
            if not quiet():
                raise RuntimeError("New work arrived before reader qualification")
            check_reader(config["contract"]["container"], *reader)
    finally:
        if get("manager/workers/qwen4")["state"] != "ready":
            if not quiet():
                raise RuntimeError("Worker busy. Restore deferred")
            start("qwen4")
        print(
            "Qwen4",
            get("manager/workers/qwen4")["state"],
            get("chat/stats")["startup_s"],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--switch-and-restore", action="store_true", required=True)
    parser.add_argument(
        "--reader", nargs=2, type=Path, metavar=("CANDIDATE", "COMPARISON")
    )
    test(parser.parse_args().reader)
