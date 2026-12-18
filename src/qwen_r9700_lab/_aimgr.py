"""Resolve desktop compatibility imports from the paired aimgr checkout."""

import os
import sys
from importlib import import_module
from pathlib import Path


def manager_module(name):
    default = Path(__file__).resolve().parents[3] / "aimgr"
    root = Path(os.environ.get("AIMGR_ROOT", default)).expanduser().resolve()
    source = root.joinpath(*name.split(".")).with_suffix(".py")
    if not source.is_file():
        raise ImportError(f"Missing {source}. Set AIMGR_ROOT to the matching aimgr checkout.")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = import_module(name)
    if Path(module.__file__).resolve() != source.resolve():
        raise ImportError(f"Conflicting {name} module. Expected {source}.")
    return module
