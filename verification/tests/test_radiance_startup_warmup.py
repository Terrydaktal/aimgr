"""Exercise the backend startup command against a loopback API and Podman stub."""

import hashlib
import json
import os
import select
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "src/qwen_r9700_lab/radiance_backend.py"
CONTAINER = "reused-backend"
CONTAINER_ID = "a" * 64
ABI = "c" * 64
MODEL = "qwen3.8-27b-uncensored-mxfp4-public-snapshot-candidate"
WARMING = "COHERENCE_PI_CONNECTION_STAGE warmup"


PODMAN = """#!/usr/bin/env python3
import datetime
import json
import os
import pathlib
import sys

p = pathlib.Path(os.environ["WARMUP_TEST_STATE"])
mode = (p / "mode").read_text()
args = sys.argv[1:]
calls = len((p / "requests").read_text().splitlines())
config = json.loads((p / "identity.json").read_text())
identity = config.get("id", "a" * 64)
hostpid = int(os.environ["WARMUP_TEST_HOST_PID"])
parentpid = int(os.environ["WARMUP_TEST_PARENT_PID"])
workerpid = config.get("worker_pid", parentpid)
if mode == "worker_change" and calls:
    workerpid = hostpid
with (p / "podman-commands").open("a") as stream:
    stream.write(json.dumps(args) + "\\n")
if args == ["inspect", "reused-backend"]:
    print(json.dumps([{
        "Id": identity, "Image": config.get("image", "synthetic-image"),
        "Path": config.get("path", "/opt/vllm/bin/python"),
        "Args": config.get("args", ["bootstrap.py", "--model", "synthetic"]),
        "Config": {
            "Cmd": config.get("cmd", ["bootstrap.py"]),
            "Entrypoint": config.get("entrypoint", ["/opt/vllm/bin/python"]),
            "Env": config.get("env", ["SYNTHETIC=1"]),
        },
        "State": {
            "Running": not (mode == "restart" and calls),
            "StartedAt": config.get("started_at", "2026-10-09T10:00:00.000000000Z"),
            "Pid": config.get("init_pid", hostpid),
        },
    }]))
elif args == ["top", identity, "hpid", "pid", "comm"]:
    print("HPID PID COMMAND")
    print(f"{config.get('engine_pid', hostpid)} 2 VLLM::EngineCore")
    print(f"{workerpid} 3 VLLM::Worker")
elif args[0] == "logs":
    assert args[-1] == identity
    if mode == "unreadable" or (mode == "unreadable_after" and calls):
        sys.exit(125)
    if "--since" in args:
        since = datetime.datetime.fromisoformat(
            args[args.index("--since") + 1].replace("Z", "+00:00")
        ).timestamp()
        for line in (p / "journal").read_text().splitlines():
            row = json.loads(line)
            if row["time"] >= since:
                print(row["message"], file=sys.stderr)
else:
    raise AssertionError(args)
"""


class Backend:
    def __init__(self, tmp_path):
        self.directory = tmp_path
        self.root = tmp_path / "cache"
        self.root.mkdir(mode=0o700)
        self.request_file = tmp_path / "requests"
        self.request_file.touch()
        self.request_started = threading.Event()
        self.allow_response = threading.Event()
        self.allow_response.set()
        self.mode("clean")
        self.identity()
        self.journal("JIT compilation during inference: historical", timestamp=1)
        fake_bin = tmp_path / "bin"
        fake_bin.mkdir()
        podman = fake_bin / "podman"
        podman.write_text(PODMAN)
        podman.chmod(0o700)
        self.env = dict(os.environ)
        self.env.update(
            PATH=str(fake_bin) + os.pathsep + self.env["PATH"],
            WARMUP_TEST_STATE=str(tmp_path),
            WARMUP_TEST_HOST_PID=str(os.getpid()),
            WARMUP_TEST_PARENT_PID=str(os.getppid()),
        )

        backend = self

        class Completions(BaseHTTPRequestHandler):
            def log_message(self, *_):
                return

            def do_POST(self):
                payload = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                with backend.request_file.open("a") as requests:
                    requests.write(
                        json.dumps(
                            {
                                "path": self.path,
                                "request_id": self.headers.get("X-Request-ID"),
                                "payload": payload,
                            },
                        )
                        + "\n"
                    )
                mode = (backend.directory / "mode").read_text()
                if mode == "jit_always" or (
                    mode == "jit_once" and len(backend.requests) == 1
                ):
                    backend.journal("JIT compilation during inference: test_kernel")
                backend.request_started.set()
                if not backend.allow_response.wait(10):
                    self.send_error(504)
                    return
                if mode == "http_error":
                    self.send_error(503)
                    return
                body = json.dumps({"choices": [{"text": "synthetic warmup"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Completions)
        self.server_thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.03},
            daemon=True,
        )
        self.server_thread.start()

    def close(self):
        self.allow_response.set()
        self.server.shutdown()
        self.server.server_close()
        self.server_thread.join()

    def mode(self, value):
        (self.directory / "mode").write_text(value)

    def identity(self, **fields):
        (self.directory / "identity.json").write_text(json.dumps(fields))

    def journal(self, message, *, timestamp=None):
        with (self.directory / "journal").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "time": time.time() if timestamp is None else timestamp,
                        "message": message,
                    }
                )
                + "\n"
            )

    @property
    def receipt(self):
        name = hashlib.sha256(CONTAINER.encode()).hexdigest() + ".json"
        return self.root / "startup-warmup" / name

    @property
    def requests(self):
        return [json.loads(line) for line in self.request_file.read_text().splitlines()]

    @property
    def commands(self):
        return [
            json.loads(line)
            for line in (self.directory / "podman-commands").read_text().splitlines()
        ]

    @contextmanager
    def start(self, *, model=MODEL, abi=ABI):
        with BACKEND.open() as source:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-",
                    "--startup-warmup",
                    str(self.root),
                    CONTAINER,
                    str(self.server.server_port),
                    abi,
                    model,
                ],
                stdin=source,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=self.env,
                text=True,
            )
        try:
            yield process
        finally:
            if process.poll() is None:
                process.kill()
            process.communicate()

    def run(self, **options):
        with self.start(**options) as process:
            stdout, stderr = process.communicate(timeout=20)
            return subprocess.CompletedProcess(
                process.args, process.returncode, stdout, stderr
            )


@pytest.fixture
def backend(tmp_path):
    instance = Backend(tmp_path)
    try:
        yield instance
    finally:
        instance.close()


def expect_ready(report, *, warmed=True):
    assert report.returncode == 0, report.stderr
    assert (WARMING in report.stdout) == warmed


def test_concurrent_launches_share_one_warmup_and_existing_receipt(backend):
    backend.allow_response.clear()
    with backend.start() as leader:
        assert backend.request_started.wait(8), (
            "The first warmup never reached the API."
        )
        with backend.start() as follower:
            assert select.select([follower.stdout], [], [], 8)[0], (
                "The second startup did not report warmup."
            )
            assert follower.stdout.readline().strip() == WARMING
            assert not backend.receipt.exists()
            backend.allow_response.set()
            leader_out, leader_error = leader.communicate(timeout=15)
            follower_out, follower_error = follower.communicate(timeout=15)
            assert leader.returncode == 0, leader_error
            assert follower.returncode == 0, follower_error
            assert leader_out.strip() == WARMING
            assert not follower_out.strip()

    (request,) = backend.requests
    assert request["path"] == "/v1/completions"
    assert request["request_id"] == "pi-radiance-startup-warmup-1"
    assert request["payload"]["model"] == MODEL
    assert request["payload"]["max_tokens"] == 96
    original = backend.receipt.read_bytes()
    previous_count = len(backend.commands)
    expect_ready(backend.run(), warmed=False)
    assert len(backend.requests) == 1
    assert not any(
        command[0] == "logs" for command in backend.commands[previous_count:]
    )
    assert backend.receipt.read_bytes() == original
    assert backend.receipt.stat().st_mode & 0o777 == 0o600
    assert backend.receipt.parent.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("mode,expected_calls", [("clean", 1), ("jit_once", 2)])
def test_warmup_reads_only_current_container_journal(backend, mode, expected_calls):
    backend.mode(mode)
    result = backend.run()
    expect_ready(result)
    assert len(backend.requests) == expected_calls
    assert backend.receipt.is_file()
    assert "historical" not in result.stderr
    assert all(cmd[-1] == CONTAINER_ID for cmd in backend.commands if cmd[0] == "logs")


@pytest.mark.parametrize(
    "mode,expected_calls",
    [
        ("unreadable", 0),
        ("unreadable_after", 1),
        ("restart", 1),
        ("http_error", 1),
        ("jit_always", 3),
        ("worker_change", 1),
    ],
)
def test_failed_warmup_cannot_publish_readiness(backend, mode, expected_calls):
    backend.mode(mode)
    result = backend.run()
    assert result.returncode != 0, result.stdout
    assert len(backend.requests) == expected_calls
    assert not backend.receipt.exists()


@pytest.mark.parametrize(
    "identity",
    [
        {"id": "b" * 64},
        {"started_at": "2026-10-09T11:00:00.000000000Z"},
        {"init_pid": os.getppid()},
        {"engine_pid": os.getppid()},
        {"worker_pid": os.getpid()},
        {"image": "another-image"},
        {"path": "/another/python"},
        {"args": ["bootstrap.py", "--different-option"]},
        {"cmd": ["another-bootstrap.py"]},
        {"entrypoint": ["/another/python"]},
        {"env": ["SYNTHETIC=2"]},
    ],
)
def test_replaced_backend_or_configuration_requires_a_fresh_warmup(backend, identity):
    expect_ready(backend.run())
    original = backend.receipt.read_bytes()
    backend.identity(**identity)
    expect_ready(backend.run())
    assert backend.receipt.read_bytes() != original
    expect_ready(backend.run(), warmed=False)
    assert len(backend.requests) == 2


def test_abi_change_requires_a_fresh_warmup(backend):
    expect_ready(backend.run())
    expect_ready(backend.run(abi="d" * 64))
    assert len(backend.requests) == 2


def test_warmup_contract_rejects_an_unpinned_model(backend):
    result = backend.run(model="different-model")
    assert result.returncode != 0
    assert not backend.receipt.exists()
    assert not backend.requests


@pytest.mark.parametrize(
    "fault",
    ["corrupt", "old-policy", "symlink", "hardlink", "permissions", "oversized"],
)
def test_malformed_or_unsafe_receipt_cannot_skip_warmup(backend, fault):
    expect_ready(backend.run())
    receipt = backend.receipt
    target = backend.directory / "unrelated-file"
    if fault == "corrupt":
        receipt.write_text("{not-valid-json")
    elif fault == "old-policy":
        value = json.loads(receipt.read_bytes())
        value["policy"] = "old-policy"
        receipt.write_text(json.dumps(value))
    elif fault == "symlink":
        target.write_text("preserve this file")
        receipt.unlink()
        receipt.symlink_to(target)
    elif fault == "hardlink":
        os.link(receipt, target)
    elif fault == "permissions":
        receipt.chmod(0o644)
    else:
        receipt.write_bytes(b"x" * 65_537)
    expect_ready(backend.run())
    assert len(backend.requests) == 2
    assert not receipt.is_symlink()
    assert receipt.stat().st_nlink == 1
    assert receipt.stat().st_mode & 0o777 == 0o600
    if fault == "symlink":
        assert target.read_text() == "preserve this file"


@pytest.mark.parametrize("fault", ["permissions", "symlink"])
def test_unsafe_receipt_directory_refuses_startup(backend, fault):
    directory = backend.receipt.parent
    if fault == "permissions":
        directory.mkdir()
        directory.chmod(0o755)
    else:
        target = backend.directory / "unrelated-directory"
        target.mkdir(mode=0o700)
        directory.symlink_to(target, target_is_directory=True)
    result = backend.run()
    assert result.returncode != 0
    assert not backend.requests
