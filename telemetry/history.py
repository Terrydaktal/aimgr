"""Retain the established, private rotating hardware history across upgrades."""

import fcntl
from pathlib import Path

from .gpu_sampler import append_sample, private_file


class History:
    def __init__(self, device):
        self.path = (
            Path.home()
            / ".local/state/aimgr/gpu-hardware"
            / (Path(device).name + ".jsonl")
        )
        self.lock = None

    def claim(self):
        if self.lock is None:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            lock = private_file(self.path.with_suffix(".jsonl.lock"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                lock.close()
                raise
            self.lock = lock

    def append(self, row):
        append_sample(self.path, row)

    def close(self):
        if self.lock:
            self.lock.close()
            self.lock = None
