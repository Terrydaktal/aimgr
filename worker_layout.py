"""Locate independent Python workers and exec a matched code/environment pair."""

import json
import os
from pathlib import Path
import re
import sys


def directories(drive, name):
    workload, subdir = {
        "clip": ("images/clip", ""),
        "face": ("images/face", ""),
        "paddle": ("images/ocr", "paddleocr"),
        "ocr": ("images/ocr", "easyocr"),
        "minilm": ("text", ""),
    }[name]
    base = Path(drive) / workload
    return base / "services" / subdir, base / "runtime" / subdir


def selected(drive, name, pointer="current"):
    services, runtime = directories(drive, name)
    service = (services / pointer).resolve(strict=True)
    if service.parent != services / "releases" or not re.fullmatch("[0-9a-f]{16}", service.name):
        raise RuntimeError(f"Invalid {name} service pointer")
    # The service pins the exact environment. Never follow two independently
    # changing pointers when starting a process during a deployment.
    version = (service / "environment").read_text().strip()
    if not re.fullmatch("[0-9a-f]{16}", version):
        raise RuntimeError(f"Invalid {name} runtime version")
    env = runtime / "releases" / version
    if env.resolve() != env or (env / "ready").read_text() != version:
        raise RuntimeError(f"Incomplete {name} environment")
    return service, env


if __name__ == "__main__":
    cfg = json.loads(Path(__file__).with_name("registry.json").read_text())
    name = sys.argv[1]
    service, env = selected(cfg["drive"], name)
    python = str(env / ".venv/bin/python")
    os.chdir(service)
    os.execv(python, [python, str(service / "worker.py"), *sys.argv[1:]])
