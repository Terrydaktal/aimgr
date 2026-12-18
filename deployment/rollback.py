"""Restore files and links changed during an unsuccessful activation."""

import os
import tempfile
from pathlib import Path


class Snapshot:
    def __init__(self, paths):
        self.items = {}
        for p in paths:
            if p.is_symlink():
                self.items[p] = p.readlink()
            elif p.exists():
                self.items[p] = (p.read_bytes(), p.stat().st_mode & 0o777)
            else:
                self.items[p] = None

    def restore(self):
        for path, old in reversed(self.items.items()):
            if old is None:
                path.unlink(missing_ok=True)
                continue
            if isinstance(old, Path) and path.is_symlink() and path.readlink() == old:
                continue
            if (
                isinstance(old, tuple)
                and not path.is_symlink()
                and path.exists()
                and path.read_bytes() == old[0]
            ):
                continue
            with tempfile.TemporaryDirectory(dir=path.parent) as folder:
                tmp = Path(folder) / "restore"
                if isinstance(old, Path):
                    tmp.symlink_to(old)
                else:
                    tmp.write_bytes(old[0])
                    tmp.chmod(old[1])
                os.replace(tmp, path)
