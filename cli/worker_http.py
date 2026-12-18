"""Standalone aimgr v1 worker client. Also distributed with pi-client."""

import http.client
import json
import os
from pathlib import Path
import re
import socket
import struct
import sys
from urllib.parse import urlencode


PORT = 18000
WORKERS = "/v1/manager/workers"
OPERATIONS = {"load", "unload", "drain", "resume", "start", "stop", "status", "health"}


def master():
    return (
        Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
        / "aimgr-tunnel/ssh"
    )


def available(host="ai", control_socket=None, *, connection=None):
    """Keep older managers on SSH until they advertise the worker routes."""
    if (
        host not in ("ai", "lewis@ai")
        or (control_socket and Path(control_socket) != master())
        or not master().is_socket()
    ):
        return False
    conn = connection or http.client.HTTPConnection("127.0.0.1", PORT, timeout=0.5)
    try:
        conn.request("GET", "/v1/manager/health")
        response = conn.getresponse()
        if response.status != 200:
            return False
        info = json.loads(response.read(4096))
        return isinstance(info, dict) and info.get("worker_control") is True
    except (OSError, http.client.HTTPException, ValueError, RecursionError):
        return False
    finally:
        if connection is None:
            conn.close()


def verify_tunnel():
    """Check that our SSH master owns the loopback listener before sending a command."""
    with socket.socket(socket.AF_UNIX) as peer:
        peer.settimeout(2)
        peer.connect(str(master()))
        pid, uid, _ = struct.unpack(
            "3i", peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        )
    if uid != os.getuid():
        raise ValueError("Unexpected aimgr tunnel owner")
    with open("/proc/net/tcp", encoding="ascii") as stream:
        listeners = {
            f"socket:[{row[9]}]"
            for line in stream
            if (row := line.split())
            and row[1] == f"0100007F:{PORT:04X}"
            and row[3] == "0A"
        }
    if len(listeners) == 1:
        for fd in Path(f"/proc/{pid}/fd").iterdir():
            try:
                if os.readlink(fd) in listeners:
                    return
            except FileNotFoundError:
                continue
    raise ValueError("Cannot verify the aimgr SSH tunnel listener")


def route(req):
    action, name = req["action"], req["target"]
    if req.get("device") is not None and action not in ("start", "load"):
        raise ValueError("--device requires a worker start or load")
    if action == "current":
        return WORKERS + "?view=current", None
    if name == "all" or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Specify one worker")
    path = f"{WORKERS}/{name}"
    body = {"schema": req.get("schema", "urn:aimgr:control:v1")}
    if action == "legacy":
        action = req["operation"]
        if action == "status":
            return path + "?" + urlencode(
                {"view": "legacy", "contract": req["contract"]}
            ), None
        if action not in ("start", "stop"):
            raise ValueError("Unsupported legacy operation")
        body.update(mode="legacy", contract=req["contract"])
    elif action == "handoff" or (action == "unload" and "contract" in req):
        body.update(mode="pinned", contract=req["contract"], profiles=req["profiles"])
        if action == "handoff":
            action = "load"
            body.update(start_service=req["start_service"], if_free=req["if_free"])
    elif action in ("status", "health"):
        return path + "?view=control", None
    elif action in ("start", "load"):
        body.update(
            {k: req[k] for k in ("if_free", "device") if req.get(k) is not None}
        )
    elif action not in OPERATIONS:
        raise ValueError("Unsupported worker operation")
    op = {"start": "load", "stop": "unload"}.get(action, action)
    return f"{path}/{op}", body


def run(req, *, connection=None):
    path, body = route(req)
    conn = connection or http.client.HTTPConnection("127.0.0.1", PORT, timeout=2300)
    try:
        conn.timeout = 2300
        if conn.sock is None:
            conn.connect()
        else:
            conn.sock.settimeout(conn.timeout)
        verify_tunnel()
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(
            "GET" if body is None else "POST",
            path,
            None if body is None else json.dumps(body),
            headers,
        )
        response = conn.getresponse()
        raw = response.read(262145)
        if len(raw) > 262144:
            raise ValueError("Oversized aimgr response")
        data = json.loads(raw)
        code = data.get("code") if isinstance(data, dict) else None
        if (
            type(code) is not int
            or not 0 <= code <= 255
            or (code == 0) != (response.status == 200)
        ):
            raise ValueError(f"Unexpected aimgr response (HTTP {response.status})")
    except http.client.HTTPException as exc:
        raise RuntimeError("aimgr response interrupted. Check worker status.") from exc
    finally:
        conn.close()
    if data.get("error"):
        print(data["error"], file=sys.stderr)
    if data.get("report") is not None:
        print(json.dumps(data["report"]))
    return code


if __name__ == "__main__":
    try:
        sys.exit(run(json.load(sys.stdin)))
    except (OSError, KeyError, ValueError, RuntimeError, TypeError) as exc:
        print(f"aimgr worker control failed: {exc}", file=sys.stderr)
        sys.exit(2)
