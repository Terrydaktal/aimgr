"""Radiance adapter for pinned releases, startup warmup and safe shutdown.

Only lifecycle, resource and numeric scheduler metadata is returned. Detached
operations survive a terminal disconnect, and all callers share a lock on the
GPU host. Stopping never escalates to SIGKILL.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import socket
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = "urn:coherence:backend-control:v1"
ACTIONS = ("status", "start", "stop")
HEX = re.compile(r"[0-9a-f]{64}\Z")
MODEL = "qwen3.8-27b-uncensored-mxfp4-public-snapshot-candidate"
SCHEDULER = Path("/dev/shm/qwen-radiance-fair-public-scheduler.json")
TAIL = Path("/dev/shm/qwen-radiance-snapshot-tail.json")
ADMISSION_DIRECTORY = Path("/dev/shm/qwen-radiance-admission-v1")
ADMISSION_RECEIPT = re.compile(
    r"optimized-startup-([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})[.]json"
)
DRM = Path("/sys/class/drm")
MEMINFO = Path("/proc/meminfo")
SCHEDULER_MAX_AGE = 10
WARMUP_STAGE = "Warming backend"
WARMUP_POLICY = "pi-startup-warmup-v1"
PI_BACKEND_SCHEMA = "coherence.pi.backend-lifecycle.v1"
PI_BACKEND_PROFILES = Path("integrations/pi/backend-lifecycle.json")
LEGACY_ADAPTER = "radiance-legacy"
FLEET_ADAPTER = "systemd-fleet"
WARMUP_WORDS = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa"
WARMUP_PAYLOAD = json.dumps(
    {
        "model": MODEL,
        "prompt": "Output exactly sixty-four short words separated by spaces. Do not stop early. "
        + " ".join([WARMUP_WORDS] * 4),
        "max_tokens": 96,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 40,
        "stream": False,
    },
    separators=(",", ":"),
).encode()


def _load_host_control():
    """Resolve the installed release, paired checkout or embedded SSH module."""
    if "_aimgr_host" in globals():
        return globals()["_aimgr_host"]
    # The standalone warmup pipe needs no host management code.
    if globals().get("__file__") in (None, "<stdin>"):
        return None
    here = Path(__file__).resolve()
    source = here.with_name("host_control.py")
    if not source.is_file():
        if len(here.parents) < 4:
            return None
        root = Path(os.environ.get("AIMGR_ROOT", here.parents[3] / "aimgr")).expanduser()
        source = root / "workers/host_control.py"
    if not source.is_file():
        return None
    loaded = sys.modules.get("host_control")
    if loaded and Path(loaded.__file__).resolve() == source.resolve():
        return loaded
    spec = importlib.util.spec_from_file_location("host_control", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_host = _load_host_control()
if _host is not None:
    # Public names retained for the existing host and VM bridge clients.
    GpuModelLockBusy = _host.GpuModelLockBusy
    gpu_model_lock = _host.gpu_model_lock
    managed_service_state = _host.managed_service_state
    inspect_container = _host.inspect_container
    resource_number = _host.resource_number
    private_directory = _host.private_directory
    bounded_json = _host.bounded_json
    STOPPED_SERVICE_STATES = _host.STOPPED_SERVICE_STATES


def portable_source():
    """Send both modules over stdin only for the unmanaged host protocol."""
    if _host is None:
        raise RuntimeError("Set AIMGR_ROOT to the matching aimgr checkout")
    return (
        "import types\n"
        "_aimgr_host = types.ModuleType('host_control')\n"
        f"exec(compile({Path(_host.__file__).read_text()!r}, 'host_control.py', 'exec'), _aimgr_host.__dict__)\n"
        f"exec(compile({Path(__file__).read_text()!r}, 'radiance_backend.py', 'exec'))\n"
    )


def host_resources():
    return _host.host_resources(DRM, MEMINFO)


def require_managed_services_stopped(profiles, legacy_label):
    return _host.require_managed_services_stopped(
        profiles, legacy_label, state_of=managed_service_state
    )


def pi_backend_profiles(root: Path) -> dict:
    """Read the local profile inventory shared by the client and GPU controller."""
    return read_backend_profiles(root / PI_BACKEND_PROFILES)


def read_backend_profiles(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size > 64 * 1024:
        raise ValueError(f"invalid Pi backend profiles file: {path}")

    def unique_pairs(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("duplicate Pi backend profile field")
        return fields

    manifest = json.loads(path.read_bytes(), object_pairs_hook=unique_pairs)
    if not isinstance(manifest, dict) or manifest.get("schema") != PI_BACKEND_SCHEMA:
        raise ValueError("unexpected Pi backend profiles schema")
    rows = manifest.get("backends")
    if not isinstance(rows, dict) or not rows:
        raise ValueError("missing Pi backend profiles")

    def matches(row, field, pattern):
        value = row.get(field)
        return isinstance(value, str) and re.fullmatch(pattern, value) is not None

    unique = {field: set() for field in ("provider", "unit", "container", "port", "localPort")}
    legacy_count = 0
    for name, row in rows.items():
        if (
            not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", name)
            or name in {"current", "profiles"}
            or not isinstance(row, dict)
            or not matches(row, "provider", r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
            or not matches(row, "label", r"[ -~]{1,80}")
            or ("model" in row and not matches(row, "model", r"[A-Za-z0-9][A-Za-z0-9_./:@-]{0,255}"))
            or ("modelFile" in row and not matches(row, "modelFile", r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}\.json"))
            or ("progressLabel" in row and not matches(row, "progressLabel", r"[ -~]{1,40}"))
            or ("preserveThinking" in row and type(row["preserveThinking"]) is not bool)
        ):
            raise ValueError(f"invalid Pi backend profile: {name!r}")
        if row.get("adapter") == FLEET_ADAPTER:
            if (
                "model" not in row
                or not matches(row, "unit", r"[A-Za-z0-9][A-Za-z0-9_.@-]{0,100}\.service")
                or not matches(row, "container", r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}")
                or not matches(row, "image", HEX)
                or ("release" in row and not matches(row, "release", r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}"))
                or ("contextWindow" in row and (
                    type(row["contextWindow"]) is not int or not 1 <= row["contextWindow"] < 2**31
                ))
                or any(type(row.get(key)) is not int or not 1 <= row[key] <= 65535 for key in ("port", "localPort"))
            ):
                raise ValueError(f"invalid systemd fleet profile: {name}")
        elif row.get("adapter") == LEGACY_ADAPTER:
            if row.keys() & {"unit", "container", "image", "port", "localPort", "release", "contextWindow"}:
                raise ValueError(f"unexpected systemd fleet fields in legacy Pi backend: {name}")
            legacy_count += 1
        else:
            raise ValueError(f"unknown Pi backend adapter: {name}")
        for field, values in unique.items():
            if field in row:
                if row[field] in values:
                    raise ValueError(f"duplicate Pi backend {field}: {row[field]}")
                values.add(row[field])
    if legacy_count != 1:
        raise ValueError("Pi backend profiles require exactly one legacy controller")
    return manifest


def legacy_contract(root: Path, *, container=None, abi=None, cache_root=None, profiles=None) -> dict:
    """Derive the same pinned contract as the existing launcher, without eval."""
    try:
        text = (root / "scripts/pi-radiance-launch-helper").read_text()
    except FileNotFoundError:
        text = (root / "scripts/pi-remote-qwen-radiance").read_text()

    def constant(name):
        found = re.findall(
            rf"^readonly {name}=([A-Za-z0-9_./@-]+)$", text, re.MULTILINE
        )
        if len(found) != 1:
            raise ValueError(f"missing pinned backend setting: {name}")
        return found[0]

    return build_contract(root, constant, container=container, abi=abi, cache_root=cache_root, profiles=profiles)


def build_contract(root: Path, constant, *, container=None, abi=None, cache_root=None, profiles=None):
    """Verify the release manifest against pins supplied by the deployment owner."""
    abi_manifest = "snapshot-abi-chat-cache-v1.json"
    try:
        raw = (root / "llm/qwen3.8" / abi_manifest).read_bytes()
    except FileNotFoundError:
        # Older installations and the lab's historical command paths supply
        # the same manifest through their previous source layout.
        try:
            raw = (root / "runtime/radiance" / abi_manifest).read_bytes()
        except FileNotFoundError:
            raw = (root / "experiments/radiance-public" / abi_manifest).read_bytes()
    runtime_abi = constant("SNAPSHOT_ABI")
    if hashlib.sha256(raw).hexdigest() != runtime_abi:
        raise ValueError("pinned backend manifest hash mismatch")
    manifest = json.loads(raw)
    name, data_abi = constant("CONTAINER"), constant("SNAPSHOT_DATA_ABI")
    if container not in (None, name) or abi not in (None, data_abi):
        raise ValueError("backend lifecycle is not configured for this deployment")
    if manifest["storage"]["data_abi"] != data_abi:
        raise ValueError("pinned snapshot identity mismatch")
    max_model_len = manifest["serving"]["max_model_len"]
    if type(max_model_len) is not int or max_model_len < 1:
        raise ValueError("invalid context window in pinned backend manifest")
    remote = Path(constant("REMOTE_ROOT"))
    patches = remote / "radiance-vllm-mxfp4"
    files = {
        str(patches / name): digest
        for name, digest in manifest["runtime"]["release_files"].items()
    }
    files.update(
        {
            str(patches / name): digest
            for name, digest in manifest["runtime"]["chat_storage"]["modules"].items()
        }
    )
    files[str(patches / "patch_streaming_snapshot.py")] = constant(
        "SNAPSHOT_PATCH_SHA256"
    )
    launcher = str(remote / "launch_public_clean_snapshot_server.sh")
    files[launcher] = constant("REMOTE_LAUNCHER_SHA256")
    cache = cache_root or constant("REMOTE_CACHE")
    snapshots = (Path("/mnt/ai-nvme/llm/qwen/snapshots/qwen3.8") if Path(cache) == Path("/mnt/ai-nvme/llm/qwen/state/qwen3.8")
                 else Path(cache) / "snapshots")
    files[str(snapshots / runtime_abi / "abi.json")] = runtime_abi
    if profiles is None:
        # The archived lab's compatibility launcher resolves to the source checkout.
        profile_root = root if (root / PI_BACKEND_PROFILES).is_file() else Path(__file__).resolve().parents[2]
        profiles = pi_backend_profiles(profile_root)["backends"]
    legacy = next(row for row in profiles.values() if row["adapter"] == LEGACY_ADAPTER)
    if legacy.get("model", MODEL) != MODEL:
        raise ValueError("legacy Pi backend profile does not match the pinned model")
    return {
        "container": name,
        "model": constant("MODEL_ID"),
        "max_model_len": max_model_len,
        "port": int(constant("REMOTE_PORT")),
        "image": constant("IMAGE_ID"),
        "runtime_abi": runtime_abi,
        "data_abi": data_abi,
        "admission_required": "radiance_admission.py" in manifest["runtime"]["chat_storage"]["modules"],
        "compatible_runtime_abis": manifest["runtime"]["memory_report"].get(
            "compatible_runtime_abis", []
        ),
        "cache_root": cache,
        "launcher": launcher,
        "files": files,
        "cache_module": str(patches / "radiance_cache.py"),
        "legacy_label": legacy["label"],
        "managed_services": [row for row in profiles.values() if row["adapter"] == FLEET_ADAPTER],
    }


class AdmissionBusy(RuntimeError):
    """The backend still owns an answer or request."""


class StartupWarmup:
    """Validate one synthetic warmup per serving worker on the backend host."""

    def __init__(self, cache_root, container, port, runtime_abi, model):
        if (
            not Path(cache_root).is_absolute()
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", container)
            or not 1 <= port <= 65535
            or not HEX.fullmatch(runtime_abi)
            or model != MODEL
        ):
            raise ValueError("invalid backend startup warmup contract")
        self.directory = Path(cache_root) / "startup-warmup"
        self.name = hashlib.sha256(container.encode()).hexdigest()
        self.container = container
        self.url = f"http://127.0.0.1:{port}/v1/completions"
        self.runtime_abi = runtime_abi
        self.model = model

    @staticmethod
    def _process(pid):
        fields = Path(f"/proc/{int(pid)}/stat").read_text().rpartition(")")[2].split()
        if fields[0] in ("Z", "X"):
            raise RuntimeError("backend process exited during startup warmup")
        return [int(pid), int(fields[19])]

    @staticmethod
    def _podman(*arguments):
        return subprocess.check_output(
            ["podman", *arguments], text=True, stderr=subprocess.DEVNULL, timeout=10
        )

    def _identity(self):
        (row,) = json.loads(self._podman("inspect", self.container))
        cid, state = row["Id"], row["State"]
        if (
            not HEX.fullmatch(cid)
            or state["Running"] is not True
            or not state["StartedAt"]
        ):
            raise RuntimeError("backend is not running for startup warmup")
        engines = []
        for line in self._podman("top", cid, "hpid", "pid", "comm").splitlines()[1:]:
            parts = line.split(maxsplit=2)
            if len(parts) == 3 and parts[2].startswith(
                ("VLLM::Engine", "VLLM::Worker")
            ):
                engines.append([parts[2], *self._process(parts[0])])
        if not engines:
            raise RuntimeError("cannot identify live backend engine for startup warmup")
        config = row.get("Config", {})
        key = {
            "policy": WARMUP_POLICY,
            "model": self.model,
            "abi": self.runtime_abi,
            "payload": hashlib.sha256(WARMUP_PAYLOAD).hexdigest(),
            "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "container": cid,
            "started": state["StartedAt"],
            "init": self._process(state["Pid"]),
            "engines": sorted(engines),
            "image": row["Image"],
            "path": row.get("Path"),
            "args": row.get("Args"),
            "config": {key: config.get(key) for key in ("Cmd", "Entrypoint", "Env")},
        }
        fingerprint = json.dumps(key, sort_keys=True, separators=(",", ":")).encode()
        return cid, hashlib.sha256(fingerprint).hexdigest()

    @staticmethod
    def _private_file(info):
        return (
            stat.S_ISREG(info.st_mode)
            and info.st_uid == os.getuid()
            and info.st_nlink == 1
            and stat.S_IMODE(info.st_mode) == 0o600
        )

    def _open_directory(self):
        self.directory.mkdir(mode=0o700, exist_ok=True)
        descriptor = os.open(
            self.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        )
        info = os.fstat(descriptor)
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
            os.close(descriptor)
            raise ValueError("unsafe startup warmup receipt directory")
        return descriptor

    def _has_receipt(self, directory, identity):
        try:
            descriptor = os.open(
                self.name + ".json",
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=directory,
            )
            with os.fdopen(descriptor, "rb") as stream:
                info = os.fstat(stream.fileno())
                if not self._private_file(info) or info.st_size > 4096:
                    return False
                record = json.loads(stream.read(4097))
        except (OSError, ValueError, UnicodeError):
            return False
        return record == {"policy": WARMUP_POLICY, "fingerprint": identity[1]}

    def _publish(self, directory, identity):
        temporary = f"{self.name}.{uuid.uuid4().hex}.tmp"
        try:
            descriptor = os.open(
                temporary,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=directory,
            )
            with os.fdopen(descriptor, "w") as stream:
                json.dump({"policy": WARMUP_POLICY, "fingerprint": identity[1]}, stream)
                stream.flush()
                os.fsync(stream.fileno())
            if self._identity() != identity:
                raise RuntimeError("backend changed during startup warmup")
            os.replace(
                temporary,
                self.name + ".json",
                src_dir_fd=directory,
                dst_dir_fd=directory,
            )
        finally:
            try:
                os.unlink(temporary, dir_fd=directory)
            except FileNotFoundError:
                pass

    @staticmethod
    def _remaining(deadline, limit):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("backend startup warmup timed out")
        return min(remaining, limit)

    def _completion(self, attempt, deadline):
        request = urllib.request.Request(
            self.url,
            data=WARMUP_PAYLOAD,
            headers={
                "Content-Type": "application/json",
                "X-Request-ID": f"pi-radiance-startup-warmup-{attempt}",
            },
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=self._remaining(deadline, 300)) as response:
            if (
                response.status != 200
                or response.url != self.url
                or len(response.read(1_048_577)) > 1_048_576
            ):
                raise RuntimeError("backend startup warmup completion failed")

    def _jit_seen(self, container_id, since, deadline):
        limit = 2048
        for _ in range(20):
            result = subprocess.run(
                [
                    "podman",
                    "logs",
                    "--since",
                    since,
                    "--tail",
                    str(limit),
                    container_id,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=self._remaining(deadline, 5),
                check=True,
            )
            output = result.stdout
            if len(output) > 4 * 1024 * 1024 or output.count(b"\n") >= limit:
                raise RuntimeError(
                    "backend startup warmup journal window is too large to verify"
                )
            if b"JIT compilation during inference" in output:
                return True
            time.sleep(self._remaining(deadline, 0.1))
        return False

    def is_ready(self):
        directory = self._open_directory()
        try:
            identity = self._identity()
            return (
                self._has_receipt(directory, identity) and self._identity() == identity
            )
        finally:
            os.close(directory)

    def ensure(self, deadline, on_wait):
        directory = self._open_directory()
        try:
            identity = self._identity()
            if self._has_receipt(directory, identity) and self._identity() == identity:
                return
            on_wait()
            lock = os.open(
                self.name + ".lock",
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                0o600,
                dir_fd=directory,
            )
            try:
                if not self._private_file(os.fstat(lock)):
                    raise ValueError("unsafe startup warmup lock")
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        time.sleep(self._remaining(deadline, 0.1))
                for attempt in range(1, 4):
                    if self._identity() != identity:
                        raise RuntimeError("backend changed during startup warmup")
                    if self._has_receipt(directory, identity):
                        return
                    # Verify journal access before sending GPU work. A healthy
                    # HTTP response alone cannot establish inference-time JIT.
                    subprocess.run(
                        ["podman", "logs", "--tail", "1", identity[0]],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=self._remaining(deadline, 5),
                        check=True,
                    )
                    since = datetime.now(UTC).isoformat().replace("+00:00", "Z")
                    self._completion(attempt, deadline)
                    if not self._jit_seen(identity[0], since, deadline):
                        self._publish(directory, identity)
                        return
                raise RuntimeError(
                    "backend startup warmup still compiled inference kernels after three attempts"
                )
            finally:
                os.close(lock)
        finally:
            os.close(directory)


class Controller(getattr(_host, "RadianceOperation", object)):
    """Supply the Radiance-specific contract to the aimgr lifecycle."""

    warmup_stage = WARMUP_STAGE
    admission_busy = AdmissionBusy

    def __init__(self, contract, *, read_only=False):
        if not hasattr(_host, "RadianceOperation"):
            raise RuntimeError("Set AIMGR_ROOT to the matching aimgr checkout")
        self.config = contract
        self.launch_process = None
        if (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", contract["container"])
            or contract["model"] != MODEL
            or type(contract["port"]) is not int
            or not 1 <= contract["port"] <= 65535
            or any(
                not HEX.fullmatch(contract[key])
                for key in ("image", "runtime_abi", "data_abi")
            )
        ):
            raise ValueError("invalid pinned backend contract")
        directory = (
            Path(contract["cache_root"]).resolve()
            / "backend-control"
            / contract["container"]
        )
        super().__init__(directory, read_only=read_only)
        self.term_path = self.directory / "term"
        self.warmup = StartupWarmup(
            contract["cache_root"],
            contract["container"],
            contract["port"],
            contract["runtime_abi"],
            contract["model"],
        )

    def matches(self, row):
        c = self.config
        args = row.get("Args", [])
        if not isinstance(args, list) or any(not isinstance(x, str) for x in args):
            return False
        lengths = [args[i + 1 : i + 2] for i, arg in enumerate(args) if arg == "--max-model-len"]
        pairs = [
            ("--served-model-name", c["model"]),
            ("--kv-cache-dtype", "fp8"),
            ("--port", str(c["port"])),
        ]
        if (
            row.get("Name") != c["container"]
            or row.get("Image") != c["image"]
            or lengths != [[str(c["max_model_len"])]]
            or any(arg.startswith("--max-model-len=") for arg in args)
            or any(
                not any(args[i : i + 2] == list(pair) for i in range(len(args) - 1))
                for pair in pairs
            )
        ):
            return False
        try:
            transfer = json.loads(args[args.index("--kv-transfer-config") + 1])
            extra = transfer["kv_connector_extra_config"]
            accepted = [c["runtime_abi"], *c["compatible_runtime_abis"]]
            tiers = extra["secondary_tiers"]
            return (
                transfer["engine_id"]
                in [f"qwen-radiance-public-clean-{item[:16]}" for item in accepted]
                and any(
                    tier.get("type") == "qwen_chat_fs"
                    and tier.get("root_dir") == f"/cache/snapshots/{c['data_abi']}/data"
                    for tier in tiers
                )
                and "--speculative-config" in args
            )
        except (KeyError, ValueError, IndexError, TypeError):
            return False

    def ready(self):
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{self.config['port']}/health", timeout=1
            ) as stream:
                if stream.status != 200:
                    return False
            with urllib.request.urlopen(
                f"http://127.0.0.1:{self.config['port']}/v1/models", timeout=1
            ) as stream:
                value = json.loads(stream.read(65537))
            return (
                isinstance(value, dict)
                and isinstance(value.get("data"), list)
                and len(value["data"]) == 1
                and isinstance(value["data"][0], dict)
                and value["data"][0].get("id") == self.config["model"]
                and value["data"][0].get("max_model_len") in (None, self.config["max_model_len"])
            )
        except (OSError, ValueError, TypeError, urllib.error.URLError):
            return False

    @staticmethod
    def started_at(row):
        try:
            return datetime.fromisoformat(row["State"]["StartedAt"]).timestamp()
        except (KeyError, ValueError, TypeError):
            raise ValueError("backend start time unavailable") from None

    def scheduler(self, row):
        return self.scheduler_counts(row, bounded_json(SCHEDULER))

    def scheduler_counts(self, row, value):
        if (
            not isinstance(value, dict)
            or type(value.get("updated_at")) not in (int, float)
            or not math.isfinite(value["updated_at"])
            or value["updated_at"] < self.started_at(row)
            or not isinstance(value.get("requests"), list)
            or len(value["requests"]) > 4096
            or any(not isinstance(item, dict) for item in value["requests"])
        ):
            return None
        # Return counts only, never request IDs, tokens, or workspace metadata.
        rows = value["requests"]
        expires = value.get("answer_lease_until")
        if expires is not None and (
            type(expires) not in (int, float)
            or not math.isfinite(expires)
            or not value["updated_at"] <= expires <= value["updated_at"] + 61
        ):
            return None
        return {
            "active_requests": len(rows),
            "queued_requests": sum(r.get("state") == "queued" for r in rows),
            "generating_requests": sum(r.get("state") == "running" for r in rows),
            "paused_requests": sum(r.get("state") == "paused" for r in rows),
            **({"active_answer": expires > time.time()} if expires is not None else {}),
        }

    def scheduler_observation(self, row, *, running, now):
        result = {"status": "unavailable", "observed_at": None, "age_seconds": None}
        if running is not True:
            result["status"] = (
                "backend_stopped" if running is False else "backend_unknown"
            )
            return result
        try:
            value = bounded_json(SCHEDULER)
            counts = self.scheduler_counts(row, value)
            if counts is None:
                return result
            updated = value["updated_at"]
            age = now - updated
            result.update(observed_at=updated, age_seconds=max(0, age))
            # Empty idle snapshots do not always change; a fresh tail heartbeat
            # from the same scheduler process can authenticate its idle state.
            if counts["active_requests"] == 0 and age > SCHEDULER_MAX_AGE:
                tail = bounded_json(TAIL)
                if (
                    type(value.get("pid")) is int
                    and value["pid"] > 0
                    and isinstance(tail, dict)
                    and tail.get("pid") == value["pid"]
                    and type(tail.get("updated_at")) in (int, float)
                    and math.isfinite(tail["updated_at"])
                    and updated <= tail["updated_at"]
                    and -5 <= now - tail["updated_at"] <= SCHEDULER_MAX_AGE
                ):
                    age = now - tail["updated_at"]
                    result.update(
                        observed_at=tail["updated_at"], age_seconds=max(0, age)
                    )
            result["status"] = "current" if -5 <= age <= SCHEDULER_MAX_AGE else "stale"
            if result["status"] == "current":
                result.update(counts)
        except (OSError, ValueError, TypeError, KeyError):
            pass
        return result

    def release_identity(self, row, matches):
        expected = {
            key: self.config[key]
            for key in ("container", "model", "image", "runtime_abi", "data_abi")
        }
        observed = None
        if row is not None:

            def label(value):
                return (
                    value
                    if isinstance(value, str)
                    and re.fullmatch(r"[A-Za-z0-9_./:-]{1,256}", value)
                    else None
                )

            observed = {
                "container": label(row.get("Name")),
                "model": None,
                "image": label(row.get("Image")),
                "runtime_abi": None,
                "runtime_abi_prefix": None,
                "data_abi": None,
            }
            args = row.get("Args")
            if isinstance(args, list):
                try:
                    observed["model"] = label(
                        args[args.index("--served-model-name") + 1]
                    )
                except (ValueError, IndexError):
                    pass
                try:
                    transfer = json.loads(args[args.index("--kv-transfer-config") + 1])
                    match = re.fullmatch(
                        r"qwen-radiance-public-clean-([0-9a-f]{16})",
                        transfer.get("engine_id", ""),
                    )
                    if match:
                        observed["runtime_abi_prefix"] = match[1]
                    tiers = transfer["kv_connector_extra_config"]["secondary_tiers"]
                    for tier in tiers:
                        match = re.fullmatch(
                            r"/cache/snapshots/([0-9a-f]{64})/data",
                            tier.get("root_dir", ""),
                        )
                        if tier.get("type") == "qwen_chat_fs" and match:
                            observed["data_abi"] = match[1]
                            break
                except (ValueError, TypeError, KeyError, IndexError, AttributeError):
                    pass
            config = row.get("Config")
            env = config.get("Env", []) if isinstance(config, dict) else []
            if isinstance(env, list):
                for item in env:
                    match = (
                        re.fullmatch(
                            r"TRITON_CACHE_DIR=/cache/runtime/([0-9a-f]{64})/triton",
                            item,
                        )
                        if isinstance(item, str)
                        else None
                    )
                    if match:
                        observed["runtime_abi"] = match[1]
                        break
        return {
            "expected": expected,
            "observed": observed,
            "matches": matches,
            "verification": "container_configuration",
        }

    def status(self, *, busy_override=None):
        now = time.time()
        issues = []
        row, running, matches, ready = None, None, None, None
        try:
            row = self.inspect()
            if row is None:
                running, matches, ready = False, True, False
            else:
                if (
                    not isinstance(row, dict)
                    or type(row["State"]["Running"]) is not bool
                ):
                    raise ValueError("invalid backend container state")
                running = row["State"]["Running"]
                matches = self.matches(row)
                ready = False
        except (
            OSError,
            ValueError,
            RuntimeError,
            TypeError,
            KeyError,
            subprocess.SubprocessError,
        ):
            row, running, matches, ready = None, None, None, None
            issues.append("container_inspection_failed")
        if running and matches:
            try:
                ready = bool(self.ready())
            except (
                OSError,
                ValueError,
                RuntimeError,
                TypeError,
                subprocess.SubprocessError,
            ):
                ready = None
                issues.append("backend_readiness_probe_failed")
        telemetry = self.scheduler_observation(row, running=running, now=now)
        counts = (
            {key: telemetry[key] for key in ("active_requests", "queued_requests")}
            if ready and telemetry["status"] == "current"
            else None
        )
        busy = self.busy() if busy_override is None else busy_override
        operation = bounded_json(self.record_path)
        if operation is not None and not isinstance(operation, dict):
            operation = None
            issues.append("operation_metadata_invalid")
        if not busy and operation and operation.get("status") == "pending":
            operation = {
                **operation,
                "status": "failed",
                "stage": "Operation interrupted",
                "error": "host lifecycle worker ended before completion",
                "finished_at": operation.get("updated_at"),
            }
        state = (
            "unavailable"
            if running is None or ready is None
            else (
                (
                    "generating"
                    if counts and telemetry["generating_requests"]
                    else "idle"
                    if counts and not counts["active_requests"]
                    else "running"
                )
                if ready
                else "starting"
                if running and matches
                else "stopped"
                if not running
                else "unavailable"
            )
        )
        if busy and operation and running is not None:
            state = "starting" if operation.get("action") == "start" else "stopping"
            if state == "starting" and operation.get("stage") == WARMUP_STAGE:
                ready = False
        started = None
        if running:
            try:
                candidate = self.started_at(row)
                if math.isfinite(candidate) and 0 < candidate <= now + 5:
                    started = candidate
            except ValueError:
                issues.append("backend_start_time_unavailable")
        operation_age = operation_elapsed = None
        if operation:
            updated, began, ended = (
                operation.get(key)
                for key in ("updated_at", "started_at", "finished_at")
            )
            if type(updated) in (int, float) and math.isfinite(updated):
                operation_age = max(0, now - updated)
            if type(began) in (int, float) and math.isfinite(began):
                endpoint = (
                    ended
                    if type(ended) in (int, float) and math.isfinite(ended)
                    else now
                )
                operation_elapsed = max(0, endpoint - began)
        return {
            "schema": SCHEMA,
            "observed_at": now,
            "host_control": {"reachable": True, "observed_at": now},
            "state": state,
            "running": running,
            "ready": ready,
            "pinned": matches,
            "container": self.config["container"],
            "model": self.config["model"],
            "busy": busy,
            "operation": operation,
            "operation_age_seconds": operation_age,
            "operation_elapsed_seconds": operation_elapsed,
            "started_at": started,
            "uptime_seconds": max(0, now - started) if started is not None else None,
            "release": self.release_identity(row, matches),
            "resources": host_resources(),
            "telemetry": {"scheduler": telemetry},
            "issues": issues,
            **(counts or {}),
        }

    def verify_release(self):
        for name, expected in self.config["files"].items():
            if not HEX.fullmatch(expected):
                raise ValueError("invalid release file identity")
            with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
                info = os.fstat(stream.fileno())
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_uid != os.getuid()
                    or info.st_nlink != 1
                    or info.st_mode & 0o022
                    or hashlib.file_digest(stream, "sha256").hexdigest() != expected
                ):
                    raise ValueError(f"pinned release file mismatch: {Path(name).name}")

    def flush_tails(self, row, *, deadline=None):
        tails = bounded_json(TAIL)
        if (
            not isinstance(tails, dict)
            or tails.get("schema") != "urn:qwen-r9700:radiance-tail-residency:v1"
        ):
            raise RuntimeError("cannot verify snapshot tails; backend left running")
        if tails.get("updated_at", 0) < self.started_at(row) or not isinstance(
            tails.get("chats"), list
        ):
            raise RuntimeError(
                "snapshot tail status belongs to an older backend; backend left running"
            )
        path = self.config["cache_module"]
        expected = self.config["files"][path]
        if (
            Path(path).is_symlink()
            or hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected
        ):
            raise ValueError("pinned snapshot flush helper mismatch")
        spec = importlib.util.spec_from_file_location("_pinned_cache_flush", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for index, tail in enumerate(tails["chats"]):
            chat = {"id": tail.get("chat_id"), "generation": tail.get("generation")}
            if any(
                not isinstance(v, str) or not HEX.fullmatch(v) for v in chat.values()
            ):
                raise ValueError("invalid snapshot tail identity")
            tokens = tail.get("tokens")
            if type(tokens) is not int or tokens < 0:
                raise ValueError("invalid snapshot tail token count")
            self.record(
                stage=f"Flushing snapshot tails ({index + 1}/{len(tails['chats'])})"
            )
            remaining = 120 if deadline is None else min(120, deadline - time.monotonic())
            if remaining <= 0:
                raise TimeoutError("snapshot tail flush timed out; backend left running")
            result = module.request_tail_flush(chat, timeout=remaining)
            if result.get("status") not in ("flushed", "already_durable"):
                raise RuntimeError("snapshot tail flush failed; backend left running")
            if type(result.get("tokens")) is not int or result["tokens"] < tokens:
                raise RuntimeError(
                    "snapshot flush did not cover the buffered tail; backend left running"
                )
        return len(tails["chats"])

    def admission_path(self, row):
        values = row.get("Config", {}).get("Env", ())
        receipts = [
            value.removeprefix("QWEN_OPTIMIZED_STARTUP_RECEIPT=")
            for value in values if value.startswith("QWEN_OPTIMIZED_STARTUP_RECEIPT=")
        ]
        receipt = ADMISSION_RECEIPT.fullmatch(Path(receipts[0]).name) if len(receipts) == 1 else None
        identity = row["Id"]
        if not receipt or not HEX.fullmatch(identity):
            raise RuntimeError("cannot identify the backend admission control socket")
        info = ADMISSION_DIRECTORY.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("unsafe backend admission control directory")
        return ADMISSION_DIRECTORY / f"{receipt[1]}.sock"

    def require_admission_socket(self, row):
        try:
            info = self.admission_path(row).lstat()
        except FileNotFoundError as error:
            raise RuntimeError("backend admission control is unavailable; backend left running") from error
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
            raise RuntimeError("invalid backend admission control socket; backend left running")

    def set_admission(self, row, *, admit):
        try:
            path = self.admission_path(row)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
                channel.settimeout(4)
                channel.connect(str(path))
                channel.sendall(json.dumps({"token": row["Id"], "admit": admit}).encode() + b"\n")
                with channel.makefile("rb") as reply:
                    result = json.loads(reply.readline(1024))
        except FileNotFoundError as error:
            raise RuntimeError("backend admission control is unavailable; backend left running") from error
        except (OSError, ValueError) as error:
            raise RuntimeError("could not confirm backend admission control") from error
        if isinstance(result, dict) and result.get("status") == "busy":
            raise AdmissionBusy("backend has an outstanding answer or request")
        if (
            not isinstance(result, dict)
            or result.get("status") != "ok"
            or result.get("instance") != path.stem
            or result.get("token") != row["Id"]
            or result.get("admit") is not admit
        ):
            raise RuntimeError("backend did not acknowledge admission control")

def startup_warmup_main(argv):
    parser = argparse.ArgumentParser(prog="radiance-backend --startup-warmup")
    parser.add_argument("cache_root")
    parser.add_argument("container")
    parser.add_argument("port", type=int)
    parser.add_argument("abi")
    parser.add_argument("model")
    args = parser.parse_args(argv)
    try:
        warmup = StartupWarmup(
            args.cache_root, args.container, args.port, args.abi, args.model
        )
        warmup.ensure(
            time.monotonic() + 900,
            lambda: print("COHERENCE_PI_CONNECTION_STAGE warmup", flush=True),
        )
        return 0
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        detail = str(error) if isinstance(error, RuntimeError) else type(error).__name__
        print(f"Radiance startup warmup failed: {detail}", file=sys.stderr)
        return 2


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--startup-warmup":
        return startup_warmup_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("--host", default="ai")
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--container")
    parser.add_argument("--abi")
    parser.add_argument("--cache-root")
    parser.add_argument("--contract-json", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    host_reachable = None
    try:
        if args.contract_json is not None:
            host_reachable = True
            report = Controller(json.loads(args.contract_json)).execute(args.action)
        else:
            config = legacy_contract(
                args.root,
                container=args.container,
                abi=args.abi,
                cache_root=args.cache_root,
            )
            if args.host == "local":
                host_reachable = True
                report = Controller(config).execute(args.action)
            else:
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*", args.host):
                    raise ValueError("invalid backend host")
                command = shlex.join(
                    [
                        "/usr/bin/python3",
                        "-",
                        args.action,
                        "--contract-json",
                        json.dumps(config),
                    ]
                )
                if args.host in ("ai", "lewis@ai"):
                    command = "~/.local/bin/aimgr request"
                    payload = json.dumps({
                        "action": "legacy", "target": "qwen38", "operation": args.action,
                        "contract": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                    })
                else:
                    payload = portable_source()
                host_reachable = False
                result = subprocess.run(
                    [
                        "ssh",
                        "-T",
                        "-o",
                        "BatchMode=yes",
                        "-o",
                        "ConnectTimeout=3",
                        args.host,
                        command,
                    ],
                    input=payload,
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                host_reachable = result.returncode == 0
                if result.returncode or len(result.stdout) > 65536:
                    raise RuntimeError(
                        "backend host control unavailable; check the SSH connection"
                    )
                report = json.loads(result.stdout)
        print(json.dumps(report))
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        message = (
            "backend host control unavailable; check the SSH connection"
            if host_reachable is False
            else str(error)[:512]
        )
        print(
            json.dumps(
                {
                    "schema": SCHEMA,
                    "state": "unavailable",
                    "host_control": {
                        "reachable": host_reachable,
                        "observed_at": time.time(),
                    },
                    "issues": [
                        "host_control_unavailable"
                        if host_reachable is False
                        else "host_status_failed"
                    ],
                    "error": message,
                }
            )
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
