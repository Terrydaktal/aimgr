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
        value = {
            **(bounded_json(self.record_path) or {}),
            **changes,
            "updated_at": time.time(),
        }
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
