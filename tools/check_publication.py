#!/usr/bin/env python3
"""Audit the engine, manager, model and launcher working trees, including pending source and local links."""

import ast
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {
    ".pt",
    ".pth",
    ".npy",
    ".npz",
    ".qkv",
    ".safetensors",
    ".gguf",
    ".hsaco",
    ".so",
    ".jsonl",
}
SECRET = re.compile(
    rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{50,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)"
)


def indexed_source(path, tracked, directories, generated=None):
    """Only follow source links and verified workspace links, within their allowed roots."""
    generated = generated or {}
    seen = set()
    while path.is_symlink():
        if path in seen:
            return False
        seen.add(path)
        if path in generated:
            path = generated[path]
            continue
        if path not in tracked:
            return False
        link = path.readlink()
        if link.is_absolute():
            return False
        path = path.parent
        for part in link.parts:
            if path.is_symlink():
                if path not in generated:
                    return False
                path = generated[path]
            if part == "..":
                if (
                    path == ROOT
                    or path.parent == ROOT.parent
                    or path.parent not in directories
                ):
                    return False
                path = path.parent
            else:
                path /= part
    return (path in tracked and path.is_file()) or (
        path in directories and path.parent != ROOT.parent and path.is_dir()
    )


def audit():
    from link_workspace import plan, roots, setup

    locations = roots()
    setup(locations, check=True)
    generated = {r / path: to for r, path, to in plan(locations)}
    tracked = set()
    labels = {}
    for repo, root in locations.items():
        if repo == "inference":
            continue
        selection = []
        if repo == "pi-client":
            selection = [
                "--",
                "launchers/radiance",
                "integrations/pi/backend-lifecycle.json",
                ".github/workflows/radiance.yml",
            ]
        names = subprocess.check_output(
            [
                "git",
                "-C",
                root,
                "ls-files",
                "-co",
                "--exclude-standard",
                "-z",
                *selection,
            ],
            text=True,
        )
        for name in names.split("\0")[:-1]:
            path = root / name
            if any((root / p).is_symlink() for p in Path(name).parents):
                continue
            if path.is_symlink() or path.is_file():
                tracked.add(path)
                labels[path] = Path(repo) / name
    directories = {d for path in tracked for d in path.parents if d != ROOT.parent}
    problems = []
    for p in sorted(tracked):
        name = str(labels[p])
        if not p.is_symlink() and not p.is_file():
            problems.append((name, "indirect/non-regular file"))
            continue
        if p.suffix in FORBIDDEN_SUFFIXES or any(
            part in {"private", "sessions", ".pi", "artifacts", "node_modules", ".venv"}
            for part in labels[p].parts
        ):
            problems.append((name, "private/generated artifact"))
        if p.is_symlink():
            if not indexed_source(p, tracked, directories, generated):
                problems.append((name, "unsafe or untracked source link"))
            continue
        if p.stat().st_size > 8 * 1024**2:
            problems.append((name, "oversized source file"))
        data = p.read_bytes()
        if SECRET.search(data):
            problems.append((name, "credential/private-key pattern"))
        if p.suffix == ".py":
            try:
                ast.parse(data, filename=name)
            except SyntaxError:
                problems.append((name, "Python syntax"))
        if p.suffix == ".json":
            try:
                json.loads(data)
            except ValueError:
                problems.append((name, "JSON syntax"))
    print(
        json.dumps({"checked_additions": len(tracked), "problems": problems}, indent=2)
    )
    return bool(problems)


if __name__ == "__main__":
    raise SystemExit(audit())
