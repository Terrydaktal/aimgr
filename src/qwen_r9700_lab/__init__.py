"""Manager adapters and the Qwen3.8 engine modules used for legacy snapshots."""

import os
from pathlib import Path

__version__ = "0.1.0"
__all__ = ["__version__"]

# Keep private SSH payloads self-contained. For local commands, the Qwen3.8
# checkout supplies its own snapshot implementation and memory accounting.
_manager = Path(__file__).resolve().parents[2]
_legacy = Path(os.environ.get("QWEN38_ROOT", _manager.parent / "qwen3.8-r9700")).expanduser()
for _tree in (_manager, _legacy):
    _package = _tree / "src/qwen_r9700_lab"
    if _package.is_dir() and str(_package) not in __path__:
        __path__.append(str(_package))
