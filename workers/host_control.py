"""Shared host resource readings, GPU exclusion and detached worker operations.

This module is also sent with the engine adapter to unmanaged SSH hosts.
Keep its imports in the standard library.
"""

import fcntl
import json
import os
import re
import socket
import stat
import subprocess
import tempfile
import time
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path

# Older clients must contend for the very same inode during a rolling upgrade.
GPU_MODEL_LOCK = "coherence-r9700-model.lock"
STOPPED_SERVICE_STATES = {"inactive", "failed"}


def bounded_text(path: Path, maximum=65536):
    """Read small kernel attributes without loading a driver or following pipes."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("non-regular host resource attribute")
        raw = stream.read(maximum + 1)
        if len(raw) > maximum:
            raise ValueError("oversized host resource attribute")
        return raw.decode("ascii").strip()


def resource_number(path: Path, maximum):
    try:
        value = bounded_text(path, 64)
        if not re.fullmatch(r"[0-9]{1,20}", value):
            return None
        number = int(value)
        return number if number <= maximum else None
    except (OSError, ValueError, UnicodeError):
        return None


def host_resources(drm=Path("/sys/class/drm"), meminfo=Path("/proc/meminfo")):
    """Command-scoped sysfs/proc sample, independent of backend lifetime."""
    gpu = None
    try:
        devices = sorted(drm.glob("card[0-9]*/device"))[:16]
    except OSError:
        devices = []
    for device in devices:
        # Select the AMD GPU, just as the shared Pi temperature reader does.
        # A different vendor's resources must not be attributed to this backend.
        try:
            if bounded_text(device / "vendor", 32) != "0x1002":
                continue
        except (OSError, ValueError, UnicodeError):
            continue
        gpu = {
            "edge_millicelsius": None,
            "junction_millicelsius": None,
            "fan_percent": None,
            "utilization_percent": resource_number(device / "gpu_busy_percent", 100),
            "vram_used_bytes": resource_number(
                device / "mem_info_vram_used", 2**53 - 1
            ),
            "vram_total_bytes": resource_number(
                device / "mem_info_vram_total", 2**53 - 1
            ),
        }
        used, total = gpu["vram_used_bytes"], gpu["vram_total_bytes"]
        if total == 0 or (used is not None and total is not None and used > total):
            gpu["vram_used_bytes"] = gpu["vram_total_bytes"] = None
        try:
            hwmons = sorted((device / "hwmon").glob("hwmon*"))[:16]
        except OSError:
            hwmons = []
        for hwmon in hwmons:
            try:
                labels = sorted(hwmon.glob("temp*_label"))[:16]
            except OSError:
                labels = []
            for label in labels:
                try:
                    kind = bounded_text(label, 32)
                except (OSError, ValueError, UnicodeError):
                    continue
                if kind in ("edge", "junction"):
                    gpu[f"{kind}_millicelsius"] = resource_number(
                        label.with_name(label.name.removesuffix("_label") + "_input"),
                        250000,
                    )
            pwm = resource_number(hwmon / "pwm1", 1000000)
            pwm_max = resource_number(hwmon / "pwm1_max", 1000000)
            if pwm is not None and pwm_max and pwm <= pwm_max:
                gpu["fan_percent"] = (pwm * 100 + pwm_max // 2) // pwm_max
        break
    ram = None
    try:
        values = {}
        for line in bounded_text(meminfo).splitlines():
            match = re.fullmatch(r"(MemTotal|MemAvailable):\s+([0-9]{1,16}) kB", line)
            if match:
                values[match[1]] = int(match[2]) * 1024
        total, available = values.get("MemTotal"), values.get("MemAvailable")
        if total and available is not None and 0 <= available <= total <= 2**53 - 1:
            ram = {
                "total_bytes": total,
                "available_bytes": available,
                "used_bytes": total - available,
            }
    except (OSError, ValueError, UnicodeError):
        pass
    return {
        "observed_at": time.time(),
        "source": "host_sysfs_proc",
        "gpu": gpu,
        "ram": ram,
    }


def private_directory(path: Path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise ValueError(f"unsafe backend control directory: {path}")


class GpuModelLockBusy(RuntimeError):
    """Another model operation already owns the GPU lock."""


@contextmanager
def gpu_model_lock(*, read_only=False):
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    info = runtime.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("unsafe GPU hand-off runtime directory")
    path = runtime / GPU_MODEL_LOCK
    flags = os.O_RDONLY if read_only else os.O_RDWR | os.O_CREAT
    try:
        descriptor = os.open(path, flags | os.O_NOFOLLOW, 0o600)
    except FileNotFoundError:
        if not read_only:
            raise
        yield runtime
        if os.path.lexists(path):
            raise GpuModelLockBusy("the GPU model lock changed during observation")
        return
    try:
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_nlink != 1
            or info.st_mode & 0o077
        ):
            raise ValueError("unsafe GPU hand-off lock")
        try:
            mode = fcntl.LOCK_SH if read_only else fcntl.LOCK_EX
            fcntl.flock(descriptor, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            raise GpuModelLockBusy("another GPU model hand-off is in progress") from None
        yield runtime
    finally:
        os.close(descriptor)


def managed_service_state(unit, label):
    result = subprocess.run(
        [
            "systemctl", "--user", "show", unit,
            "--property=LoadState,ActiveState,InvocationID,Restart",
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    state = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    if result.returncode and state.get("LoadState") != "not-found":
        raise RuntimeError(f"cannot determine the {label} service state")
    if state.get("ActiveState") not in {
        "active", "activating", "deactivating", "failed", "inactive", "reloading",
    }:
        raise RuntimeError(f"unrecognized {label} service state")
    return state


def inspect_container(name, label, *options):
    """Return Podman output, or None only for a confirmed missing container."""
    for _ in range(2):
        result = subprocess.run(
            ["podman", "container", "inspect", *options, name],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout
        exists = subprocess.run(
            ["podman", "container", "exists", name],
            capture_output=True,
            timeout=5,
            check=False,
        )
        if exists.returncode == 1:
            return None
        if exists.returncode != 0:
            break
        # Creation can land between inspect and exists. Retry once to get the
        # actual identity before the caller checks the pinned deployment.
    raise RuntimeError(f"cannot inspect the {label} container")


def require_managed_services_stopped(profiles, legacy_label, *, state_of=managed_service_state):
    for profile in profiles:
        label = profile["label"]
        state = state_of(profile["unit"], label)["ActiveState"]
        if state not in STOPPED_SERVICE_STATES:
            raise RuntimeError(f"{label} owns the R9700. Switch to {legacy_label} before starting it.")
        exists = subprocess.run(
            ["podman", "container", "exists", profile["container"]],
            capture_output=True,
            timeout=5,
            check=False,
        )
        if exists.returncode != 1:
            raise RuntimeError(f"cannot confirm the {label} container is stopped")


def bounded_json(path: Path, maximum=2 * 1024 * 1024):
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_size > maximum
        ):
            raise ValueError("unsafe backend metadata")
        data = stream.read(maximum + 1)
        if len(data) > maximum:
            raise ValueError("oversized backend metadata")
        return json.loads(data)


class ManagedOperation:
    """Serialize worker operations and retain their progress across disconnects.

    The adapter supplies status, operation_complete, start and stop.
    """

    def __init__(self, directory, *, read_only=False):
        self.directory = directory
        if not read_only:
            private_directory(directory.parent)
            private_directory(directory)
        self.record_path = directory / "operation.json"
        self.lock_path = directory / "operation.lock"

    def lock(self):
        descriptor = os.open(
            self.lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
        )
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_nlink != 1
            or info.st_mode & 0o077
        ):
            os.close(descriptor)
            raise ValueError("unsafe backend control lock")
        return descriptor

    def busy(self):
        descriptor = self.lock()
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return False
            except BlockingIOError:
                return True
        finally:
            os.close(descriptor)

    def record(self, **changes):
        previous = bounded_json(self.record_path) or {}
        now = time.time()
        value = {
            **previous,
            **changes,
            "updated_at": now,
        }
        if changes.get("id") and changes["id"] != previous.get("id"):
            value.update(started_at=now, finished_at=None, stages=[])
        if changes.get("stage") and (changes["stage"] != previous.get("stage") or value.get("started_at")==now):
            stage = changes["stage"].split(" (",1)[0][:80]
            stages = value.get("stages",[])
            if not stages or stages[-1]["stage"]!=stage:
                value["stages"] = stages[-15:]+[dict(stage=stage, at_ms=max(0,round(1000*(now-value.get("started_at",now)))))]
        if changes.get("status") in ("complete", "failed"):
            value["finished_at"] = now
        descriptor, name = tempfile.mkstemp(dir=self.directory, prefix=".operation-")
        try:
            with os.fdopen(descriptor, "w") as stream:
                json.dump(value, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, self.record_path)
        finally:
            Path(name).unlink(missing_ok=True)
        return value

    def worker(self, action, descriptor):
        try:
            (self.start if action == "start" else self.stop)(time.monotonic() + 900)
            self.record(
                status="complete",
                stage="Backend ready" if action == "start" else "Backend stopped",
            )
        except Exception as error:  # noqa: BLE001 - Persist any detached worker failure for the caller.
            message = (str(error).splitlines() or [type(error).__name__])[0][:512]
            self.record(status="failed", error=message, stage="Operation failed")
        finally:
            os.close(descriptor)

    def detach(self, action, descriptor):
        pid = os.fork()
        if pid == 0:
            try:
                os.setsid()
                if os.fork():
                    os._exit(0)
                with open(os.devnull, "r+b", buffering=0) as null:
                    for number in (0, 1, 2):
                        os.dup2(null.fileno(), number)
                self.worker(action, descriptor)
            finally:
                os._exit(0)
        os.waitpid(pid, 0)

    def execute(self, action):
        if action not in ("status", "start", "stop"):
            raise ValueError("usage: /backend [status|start|stop]")
        if action == "status":
            return self.status()
        descriptor = self.lock()
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                operation = bounded_json(self.record_path)
                if not operation or operation.get("action") != action:
                    raise RuntimeError(
                        "another backend operation is in progress; use /backend status"
                    )
                return self.status()
            current = self.status(busy_override=False)
            if self.operation_complete(action, current):
                return {**current, "busy": False, "operation": None}
            self.record(
                id=uuid.uuid4().hex,
                action=action,
                status="pending",
                stage="Starting operation",
                error=None,
                log_path=None,
                flushed_chats=None,
            )
            self.detach(action, descriptor)
            # The child owns this open-file-description lock until the operation finishes.
            return self.status()
        finally:
            os.close(descriptor)


class RadianceOperation(ManagedOperation):
    """Manage the pinned container through the engine's readiness and drain hooks.

    Host policy lives with the GPU lock, detached operation record and service
    manager. The engine supplies matches, ready, warmup, verify_release,
    admission, flush_tails and status. Both installed and SSH workers use this
    implementation.
    """

    def operation_complete(self, action, current):
        if not current["pinned"]:
            raise RuntimeError("container differs from the pinned backend")
        if action == "start":
            return current["ready"] and self.warmup.is_ready()
        return not current["running"]

    def service_state(self):
        if unit := self.config.get("unit"):
            return managed_service_state(unit, self.config["legacy_label"])
        return None

    def inspect(self):
        output = inspect_container(self.config["container"], "backend")
        if output is None:
            return None
        if len(output) > 2 * 1024 * 1024:
            raise ValueError("oversized container inspection")
        rows = json.loads(output)
        if len(rows) != 1:
            raise ValueError("unexpected container inspection")
        return rows[0]

    def port_occupied(self):
        with socket.socket() as probe:
            probe.settimeout(1)
            return probe.connect_ex(("127.0.0.1", self.config["port"])) == 0

    def start(self, deadline, *, gpu_lock_held=False):
        self.record(stage="Verifying pinned release")
        self.verify_release()
        row = self.inspect()
        if row and not self.matches(row):
            raise RuntimeError("existing container differs from the pinned backend")
        if row is None:
            if self.port_occupied():
                raise RuntimeError("backend port is occupied by another process")
            # Keep the lock until the pinned worker is discoverable and ready.
            lock = nullcontext() if gpu_lock_held else gpu_model_lock()
            with lock:
                self._start_pinned(deadline, row)
        else:
            self._start_pinned(deadline, row)

    def _start_pinned(self, deadline, row):
        if row is None:
            require_managed_services_stopped(self.config["managed_services"], self.config["legacy_label"])
            if unit := self.config.get("unit"):
                if unit != "qwen38-radiance.service":
                    raise ValueError("unrecognised worker service")
                subprocess.run(["systemctl", "--user", "start", unit], check=True, timeout=60)
                process = None
                self.record(stage="Loading model and preparing GPU")
            else:
                # Older launchers created cache_root/logs with normal 0755 mode.
                # Keep lifecycle logs inside our owner-only control directory;
                # do not impose its private-directory contract on that old folder.
                logdir = self.directory / "logs"
                private_directory(logdir)
                descriptor, name = tempfile.mkstemp(
                    dir=logdir, prefix="pi-backend-", suffix=".log"
                )
                with os.fdopen(descriptor, "wb") as log:
                    process = subprocess.Popen(
                        [self.config["launcher"]],
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                    )
                self.launch_process = process
                self.record(stage="Loading model and preparing GPU", log_path=name)
        elif not row["State"].get("Running"):
            # The pinned production launcher uses --rm; do not reuse a stale stopped container.
            raise RuntimeError(
                "a stopped container remains; remove it through the host deployment tools"
            )
        else:
            process = None
            self.record(stage="Waiting for backend readiness")
        while time.monotonic() < deadline:
            row = self.inspect()
            if row and not self.matches(row):
                raise RuntimeError("started container differs from the pinned backend")
            if row and row["State"].get("Running") and self.ready():
                if self.config.get("admission_required"):
                    self.require_admission_socket(row)
                self.warmup.ensure(deadline, lambda: self.record(stage=self.warmup_stage))
                return
            if not row and self.config.get("unit"):
                state = self.service_state()
                if state["ActiveState"] in STOPPED_SERVICE_STATES:
                    raise RuntimeError("Qwen3.8 service exited during startup. Check its journal.")
            if process and process.poll() is not None and not row:
                raise RuntimeError(
                    "backend startup failed; see the recorded startup log on the host"
                )
            time.sleep(0.4 if row and row["State"].get("Running") else 1)
        raise TimeoutError("backend startup is still pending; use /backend status")

    def same_instance(self, row):
        current = self.inspect()
        return (
            current is not None
            and current["Id"] == row["Id"]
            and current["State"]["Running"]
            and current["State"]["StartedAt"] == row["State"]["StartedAt"]
            and self.matches(current)
        )

    def signal_sent(self, identity):
        try:
            return self.term_path.read_text(encoding="ascii") == identity
        except FileNotFoundError:
            return False

    def signal_shutdown(self, row):
        # A repeated TERM can interrupt vLLM's draining signal handler.
        container_id = row["Id"]
        descriptor, name = tempfile.mkstemp(dir=self.directory, prefix=".term-")
        try:
            with os.fdopen(descriptor, "w", encoding="ascii") as marker:
                marker.write(container_id)
            os.replace(name, self.term_path)
        finally:
            Path(name).unlink(missing_ok=True)
        result = subprocess.run(
            ["podman", "kill", "--signal", "TERM", container_id],
            capture_output=True,
            timeout=10,
            check=False,
        )
        if result.returncode:
            raise RuntimeError("graceful shutdown signal could not be delivered")

    def begin_shutdown(self, row, deadline, *, wait_idle=False):
        if self.signal_sent(row["Id"]):
            return
        self.record(stage="Waiting for active requests to finish before flushing caches")
        try:
            while True:
                try:
                    self.set_admission(row, admit=False)
                    break
                except self.admission_busy:
                    if not wait_idle:
                        raise
                    if time.monotonic() >= deadline:
                        raise TimeoutError("active requests have not finished; backend left running") from None
                    time.sleep(0.5)
            if not self.same_instance(row):
                raise RuntimeError("backend changed during shutdown; replacement left running")
            self.record(flushed_chats=self.flush_tails(row, deadline=deadline))
            if not self.same_instance(row):
                raise RuntimeError("backend changed during shutdown; replacement left running")
            if time.monotonic() >= deadline:
                raise TimeoutError("snapshot preparation exceeded the shutdown deadline")
            self.record(stage="Graceful shutdown; draining cache writes")
            self.signal_shutdown(row)
        except self.admission_busy:
            raise
        except BaseException as error:
            try:
                if not self.signal_sent(row["Id"]) and self.same_instance(row):
                    self.set_admission(row, admit=True)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as reopen_error:
                error.add_note(f"Admission could not be reopened: {reopen_error}")
            raise

    def stop(self, deadline):
        row = self.inspect()
        if row is None or not row["State"].get("Running"):
            return
        if not self.matches(row):
            raise RuntimeError(
                "refusing to stop a container outside the pinned deployment"
            )
        self.begin_shutdown(row, deadline, wait_idle=True)
        container_id = row["Id"]
        while time.monotonic() < deadline:
            current = self.inspect()
            if (
                current is None
                or current["Id"] != container_id
                or not current["State"].get("Running")
            ):
                return
            time.sleep(0.5)
        raise TimeoutError("graceful shutdown is still pending; no force-kill was sent")
