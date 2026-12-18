"""Inspect the scheduler or cancel a queued job over the shared SSH tunnel."""

import http.client
import json
import re
from cli import worker_http

PATHS = {
    "queue": "scheduling/queue",
    "scheduling": "scheduling/policy",
    "events": "events",
    "capabilities": "capabilities",
}
COMMANDS = {*PATHS, "cancel"}


def show(cmd, data, raw):
    if raw:
        print(json.dumps(data), flush=True)
    elif cmd == "queue":
        print(f"{'Job':16}  {'Worker':10} {'Class':12} {'Place':5}  {'Wait':7} Reason")
        for row in data["jobs"]:
            print(
                f"{row['id']:16}  {row['worker']:10} {row['priority']:12} {row['position'] or '-':>5}  {row['seconds']:6.1f}s {row.get('reason') or row['phase']}"
            )
        if not data["jobs"]:
            print("No queued requests")
    elif cmd == "events":
        if data["event"] != "keepalive":
            print(
                " ".join(
                    str(data[k])
                    for k in ("sequence", "event", "worker", "action", "code")
                    if k in data
                ),
                flush=True,
            )
    elif cmd == "cancel":
        print("Cancellation requested")
    else:
        print(json.dumps(data, indent=2))


def main(argv):
    cmd, *args = argv
    raw = "--json" in args
    if raw:
        args.remove("--json")
    if cmd == "cancel":
        if len(args) != 1 or not re.fullmatch("[0-9a-f]{16}", args[0]):
            raise ValueError("Expected a job ID from aimgr queue")
        path = f"jobs/{args[0]}/cancel"
    else:
        if args:
            raise ValueError(f"Expected aimgr {cmd} [--json]")
        path = PATHS[cmd]
    conn = http.client.HTTPConnection("127.0.0.1", worker_http.PORT, timeout=40)
    try:
        conn.connect()
        worker_http.verify_tunnel()
        conn.request("POST" if cmd == "cancel" else "GET", "/v1/manager/" + path)
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError(f"aimgr {cmd} failed (HTTP {r.status})")
        if cmd == "events":
            while line := r.readline(65537):
                if len(line) > 65536:
                    raise ValueError("Oversized event")
                show(cmd, json.loads(line), raw)
        else:
            data = r.read(1048577)
            if len(data) > 1048576:
                raise ValueError("Oversized response")
            show(cmd, json.loads(data), raw)
        return 0
    except http.client.HTTPException as exc:
        raise RuntimeError("aimgr connection interrupted") from exc
    finally:
        conn.close()
