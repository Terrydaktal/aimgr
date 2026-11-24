"""Shared host operations extracted from the Radiance controller."""

import fcntl
import json
import os
import re
import stat
import tempfile
import time
import uuid
from pathlib import Path

ACTIONS = ("status", "start", "stop")


DRM = Path("/sys/class/drm")
MEMINFO = Path("/proc/meminfo")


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


def host_resources():
    """Command-scoped sysfs/proc sample, independent of backend lifetime."""
    gpu = None
    try:
        devices = sorted(DRM.glob("card[0-9]*/device"))[:16]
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
        for line in bounded_text(MEMINFO).splitlines():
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

    The adapter supplies status, start and stop.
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
            value.update(started_at=now, finished_at=None)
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
        if action not in ACTIONS:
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
            if not current["pinned"]:
                raise RuntimeError("container differs from the pinned backend")
            if (action == "start" and current["ready"]) or (
                action == "stop" and not current["running"]
            ):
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
