#!/usr/bin/env python3
"""Desktop entry point for the aimgr worker, cache and tunnel commands."""

import http.client
import json
import os
import subprocess
import sys
from pathlib import Path

import control

HELP = """NAME
    aimgr - manage AI workers, inspect chat caches and control the desktop tunnel

SYNOPSIS
    aimgr [overview | status | health | metrics | telemetry] [WORKER]
    aimgr usage [WORKER]
    aimgr queue|scheduling|capabilities|events [--json]
    aimgr cancel JOB_ID [--json]
    aimgr doctor|jobs|models|releases|gpu|history|logs|benchmark [WORKER] [--json]
    aimgr storage [--json]
    aimgr watch [WORKER] [--once] [--interval SECONDS]
    aimgr deploy [WORKER] [--prepare]
    aimgr rollback [WORKER]
    aimgr current
    aimgr start|load WORKER [--if-free] [--device auto|gpu|cpu]
    aimgr stop|unload|drain|resume WORKER
    aimgr flush qwen38
    aimgr request < request.json
    aimgr llm cache [status | list | show CHAT | verify CHAT | watch | audit] [OPTIONS]
    aimgr llm cache clear --model qwen4|qwen3.8|all [--dry-run | --apply] [--json]
    aimgr llm cache delete CHAT_ID --model qwen4|qwen3.8 [--apply]
    aimgr llm cache gc --model qwen4 [--apply]
    aimgr llm cache dedupe --model qwen3.8 [--apply]
    aimgr llm cache clean [--category synthetic|diagnostics|orphaned] [--apply]
    aimgr tunnel [status | start | stop | restart]

DESCRIPTION
    The default overview lists workers and GPU usage. Status and health show
    worker details. Metrics reports request counters. Telemetry reports sensors
    and inference activity. Current identifies the selected chat backend.
    Usage reports application requests, CPU worker time, GPU slot time,
    estimated GPU busy time and sampled worker VRAM since manager startup.

OPTIONS
    --limit N           Limit logs or loopback benchmark samples to 1–500.
    --if-free           Only start a chat worker if the GPU is available.
    --device DEVICE     Choose placement for a Python worker.
    -h, --help          Show help. See also aimgr llm cache --help.

OPERATION
    Run aimgr overview to see worker names. Load and unload are aliases for
    start and stop. Drain blocks new requests and resume admits them again.
    Flush publishes buffered Qwen3.8 checkpoints. Request accepts manager JSON.
    Cache clear previews snapshot removal. Stop selected workers before --apply.
    aimgr llm cache opens the desktop dashboard. aimgr cache is an alias.
    Tunnel controls the shared user service.

EXAMPLES
    aimgr
    aimgr status qwen4
    aimgr start qwen4 --if-free
    aimgr llm cache audit
    aimgr tunnel status

FILES
    ~/.config/systemd/user/aimgr-tunnel.service
    $XDG_RUNTIME_DIR/aimgr-tunnel/ssh

PATHS
    SSH host ai runs ~/.local/bin/aimgr. QWEN38_ROOT selects the Qwen3.8
    checkout for cache inspection. It defaults to the sibling inference folder.

SECURITY NOTES
    Worker controls use the shared SSH tunnel. Any process with access to
    either loopback endpoint can manage workers. Keep both ends bound to
    127.0.0.1. The private socket remains available via aimgr request. Stopping or
    restarting the tunnel interrupts every client sharing port 18000.

EXIT STATUS
    Worker, cache and systemd exit codes are preserved. SSH errors return 255.
    Invalid commands and unavailable local dependencies return 2.

AUTHORS
    aimgr maintainers.
"""

LLM_USAGE = "usage: aimgr llm cache [COMMAND] [OPTIONS]\nRun aimgr llm cache --help for details."
TUNNEL_USAGE = "usage: aimgr tunnel [status | start | stop | restart]"


def tunnel(argv):
    if argv in (["--help"], ["-h"]):
        print(TUNNEL_USAGE)
        return 0
    action = argv[0] if argv else "status"
    if len(argv) > 1 or action not in {"status", "start", "stop", "restart"}:
        print(TUNNEL_USAGE, file=sys.stderr)
        return 2
    return subprocess.run(
        ["/usr/bin/systemctl", "--user", "--no-pager", action, "aimgr-tunnel.service"],
        check=False,
    ).returncode


def cache(argv):
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from llm_cache.usage import HELP, vllm_help

    prog = "aimgr llm cache"
    if argv in (["-h"], ["--help"]):
        print(HELP.replace("kv-cache", prog), end="")
        raise SystemExit(0)
    if argv[:1] == ["vllm"] and any(arg in {"-h", "--help"} for arg in argv[1:]):
        print(vllm_help(prog), end="")
        return 0

    src = Path(os.environ.get("INFERENCE_ROOT", root)).expanduser() / "src"
    adapters = ("kv_cache_store", "radiance_cache_audit", "radiance_memory")
    legacy = Path(
        os.environ.get("QWEN38_ROOT", root.parent / "qwen3.8-r9700")
    ).expanduser()
    for name in adapters:
        folder = (
            src
            if name == "kv_cache_store" or "INFERENCE_ROOT" in os.environ
            else legacy / "src"
        )
        path = folder / "qwen_r9700_lab" / f"{name}.py"
        if not path.is_file():
            print(
                f"{prog}: missing {path}. Check QWEN38_ROOT or the legacy INFERENCE_ROOT override.",
                file=sys.stderr,
            )
            return 2
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from llm_cache import kv_cache

    return kv_cache.main(argv, prog=prog)


def remote_request():
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    # OpenSSH reuses the service's master when present. A stopped tunnel still
    # permits an independent SSH control connection to the same host.
    return [
        "/usr/bin/ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=5",
        "-S",
        str(runtime / "aimgr-tunnel/ssh"),
        "ai",
        "~/.local/bin/aimgr request",
    ]


def worker(argv):
    from cli import worker_http

    args = control.parse_args(argv or ["overview"])
    if args.action == "current" or (
        args.action in worker_http.OPERATIONS and args.target != "all"
    ):
        connection = http.client.HTTPConnection(
            "127.0.0.1", worker_http.PORT, timeout=0.5
        )
        try:
            if worker_http.available(connection=connection):
                return worker_http.run(vars(args), connection=connection)
        finally:
            connection.close()
    cmd = remote_request()
    # The remote command is constant. Send user-supplied values only on stdin.
    payload = None if args.action == "request" else json.dumps(vars(args)).encode()
    overview = args.action == "overview"
    proc = subprocess.run(
        cmd, input=payload, stdout=subprocess.PIPE if overview else None, check=False
    )
    if overview and proc.returncode == 0:
        control.overview(json.loads(proc.stdout))
    return proc.returncode


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    try:
        root = Path(__file__).resolve().parents[1]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from cli.commands.operations import COMMANDS
        from cli.commands.operations import main as operate

        from cli.commands import manager

        if (
            argv
            and argv[0] in manager.COMMANDS
            and not {"--help", "-h"}.intersection(argv)
        ):
            return manager.main(argv)
        if argv and argv[0] in COMMANDS:
            return operate(argv, control.overview)
        if argv[:1] == ["cache"]:
            argv = ["llm", *argv]
        if argv[:1] == ["llm"]:
            if argv[1:2] == ["cache"]:
                return cache(argv[2:])
            if argv[1:] in ([], ["--help"], ["-h"]):
                print(LLM_USAGE)
                return 0
            print(LLM_USAGE, file=sys.stderr)
            return 2
        if argv[:1] == ["tunnel"]:
            return tunnel(argv[1:])
        if "--help" in argv or "-h" in argv:
            print(HELP, end="")
            return 0
        return worker(argv)
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        print(f"aimgr: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
