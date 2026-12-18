"""Rehearse compatibility setup in disposable checkouts."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

LINKER = Path(__file__).resolve().parents[2] / "tools/link_workspace.py"


@pytest.fixture
def workspace(tmp_path):
    for name in ("aimgr", "qwen4-r9700"):
        subprocess.run(
            ["git", "-C", tmp_path, "init", "-q", "-b", "main", name], check=True
        )
    root = tmp_path / "aimgr"
    (root / "tools").mkdir()
    shutil.copyfile(LINKER, root / "tools/link_workspace.py")
    (root / "tools/legacy-paths.json").write_text(
        json.dumps([["aimgr", "qwen4-r9700", ["engine.py"]]])
    )
    (tmp_path / "qwen4-r9700/engine.py").write_text("value = 1\n")
    return root


def link(root, *args):
    return subprocess.run(
        [sys.executable, root / "tools/link_workspace.py", "--legacy", *args],
        text=True,
        capture_output=True,
        env={"HOME": str(root.parent)},
        check=False,
    )


def test_links_are_relative_local_idempotent_and_checked(workspace):
    root = workspace
    target = root / "engine.py"
    exclude = root / ".git/info/exclude"
    exclude.write_text("/local-file\n")
    assert link(root, "--check").returncode != 0
    assert not target.is_symlink()
    assert link(root).returncode == 0
    assert not target.readlink().is_absolute()
    assert target.resolve(strict=True) == root.parent / "qwen4-r9700/engine.py"
    subprocess.run(["git", "-C", root, "check-ignore", "-q", "engine.py"], check=True)
    rules = exclude.read_text()
    assert rules.startswith("/local-file\n")
    assert link(root).returncode == link(root, "--check").returncode == 0
    assert exclude.read_text() == rules
    target.unlink()
    target.write_text("local work")
    assert link(root).returncode != 0
    assert target.read_text() == "local work"


def test_two_owners_are_rejected_before_creating_links(workspace):
    path = workspace / "tools/legacy-paths.json"
    path.write_text(json.dumps(json.loads(path.read_text()) * 2))
    assert link(workspace).returncode != 0
    assert not (workspace / "engine.py").is_symlink()


def test_workspace_refuses_existing_inference_repository(workspace):
    (workspace.parent / "inference/.git").mkdir(parents=True)
    assert link(workspace).returncode != 0
    assert not (workspace / "engine.py").is_symlink()


def test_minimal_pi_setup_does_not_create_a_combined_checkout(workspace):
    parent = workspace.parent
    client = parent / "pi-client"
    subprocess.run(
        ["git", "-C", parent, "init", "-q", "-b", "main", "pi-client"], check=True
    )
    launcher = client / "launchers/radiance"
    (launcher / "scripts").mkdir(parents=True)
    (launcher / "scripts/pi-remote-qwen-radiance").touch()
    (workspace / "src").mkdir()
    (workspace / "scripts").mkdir()
    for name in (
        "kv-cache",
        "qwen-radiance-cache",
        "qwen-radiance-cache-prune",
        "qwen-radiance-gpu-temperature",
        "qwen-radiance-scheduler-status",
    ):
        (workspace / "scripts" / name).touch()
    for model in ("qwen3.8", "qwen4"):
        (parent / f"{model}-r9700/llm" / model).mkdir(parents=True)
    for args in ([], ["--check"]):
        subprocess.run(
            [sys.executable, workspace / "tools/link_workspace.py", *args],
            check=True,
            env={"HOME": str(parent)},
        )
    assert (launcher / "src").resolve() == workspace / "src"
    assert not (parent / "inference").exists()
