"""Operational commands use the private SSH control plane."""

import argparse
import json
import os
import subprocess
import urllib.request
from pathlib import Path

from cli.display.dashboard import display, watch

COMMANDS = {
    "doctor",
    "models",
    "releases",
    "storage",
    "gpu",
    "watch",
    "jobs",
    "history",
    "logs",
    "benchmark",
    "deploy",
    "rollback",
}


def host(action, target="all", limit=20):
    payload = json.dumps(dict(action=action, target=target, limit=limit)).encode()
    proc = subprocess.run(
        [
            "/usr/bin/ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=5",
            "-S",
            str(
                Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
                / "aimgr-tunnel/ssh"
            ),
            "ai",
            "~/.local/bin/aimgr request",
        ],
        input=payload,
        stdout=subprocess.PIPE,
        timeout=120,
    )
    if proc.returncode and not proc.stdout:
        raise ValueError(
            "SSH connection to ai failed"
            if proc.returncode == 255
            else "Remote aimgr command failed"
        )
    return json.loads(proc.stdout)


def desktop_checks(data):
    from deployment.releases import client_paths

    def check(key, fn):
        try:
            detail = fn()
            if detail is False:
                raise ValueError("release or API mismatch")
            data["checks"][key] = {"ok": True, "detail": "verified"}
        except Exception as exc:
            data["checks"][key] = {"ok": False, "detail": str(exc)}
            data["ok"] = False

    check("ssh", lambda: True)

    def tunnel():
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            "http://127.0.0.1:18000/v1/manager/health", timeout=5
        ) as reply:
            status = json.load(reply)
            return (
                status["ok"]
                and status["api"] == 1
                and status["build"] == data["checks"]["manager"]["detail"]
            )

    check("tunnel", tunnel)
    for name, file in client_paths().items():
        check(
            name, lambda: json.loads(file.read_text())["backends"] == data["profiles"]
        )


def main(argv, overview):
    action = argv[0]
    parser = argparse.ArgumentParser(prog="aimgr " + action)
    if action != "storage":
        parser.add_argument("target", nargs="?", default="all")
    if action in ("deploy", "rollback"):
        if action == "deploy":
            parser.add_argument("--prepare", action="store_true")
        args = parser.parse_args(argv[1:])
        from deployment.releases import transaction

        transaction(args.target, action == "rollback", getattr(args, "prepare", False))
        return 0
    if action == "watch":
        parser.add_argument("--once", action="store_true")
        parser.add_argument("--interval", type=float, default=2)
        args = parser.parse_args(argv[1:])
        if not 0.5 <= args.interval <= 300:
            parser.error("expected --interval between 0.5 and 300 seconds")
        watch(lambda op: host(op, args.target), overview, args.once, args.interval)
        return 0
    if action in ("logs", "benchmark"):
        parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv[1:])
    target = getattr(args, "target", "all")
    limit = getattr(args, "limit", 20)
    if not 1 <= limit <= 500:
        parser.error("limit must be between 1 and 500")
    if action == "benchmark" and target in ("qwen4", "qwen38"):
        state = host("status", target)[target]
        if state.get("state") != "ready" or any(
            state.get(k) for k in ("queued", "active", "waiting", "in_flight")
        ):
            parser.error("load the chat worker and wait until it is idle")
        script = Path(__file__).resolve().parents[2] / "benchmarks/bin/measure_chat_stages.py"
        return subprocess.call(["python3", str(script), state["model"]])
    if action == "benchmark" and target != "all":
        if target not in {"face", "clip", "paddle", "ocr", "minilm"} or args.json:
            parser.error(
                "worker benchmarks accept clip, face, paddle, ocr or minilm and print one JSON result per batch"
            )
        root = Path.home() / "Dev/iris/tools/media_indexer"
        return subprocess.call(
            [
                root / ".venv/bin/python",
                root / "benchmark_workers.py",
                "--workers",
                target,
                "--sizes",
                "1",
                "4",
                "8",
                *(
                    ["--precision", "fp32", "fp16", "bf16", "--repeat", "2", "--mixed"]
                    if target == "clip"
                    else []
                ),
            ]
        )
    report = host("overview" if action == "gpu" else action, target, limit)
    if action == "doctor":
        desktop_checks(report)
    display(action, report, args.json)
    return int(action == "doctor" and not report["ok"])
