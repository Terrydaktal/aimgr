"""Run the cache scripts exactly as an SSH host with only Python installed."""

import json
import shlex
import subprocess
import sys
from argparse import Namespace

import pytest

import registry


@pytest.mark.engine
def test_cache_payloads_are_self_contained(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(registry.ROOT / "src"))
    monkeypatch.setenv("HOME", str(tmp_path))
    from llm_cache import kv_cache as kv

    root = tmp_path / "state/qwen3.8"
    root.mkdir(parents=True)
    path = tmp_path / ".config/aimgr/registry.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "workers": {"qwen38": {"model": "legacy"}},
                "contract": {
                    "cache_root": str(root),
                    "data_abi": "a" * 64,
                    "runtime_abi": "rt",
                },
            }
        )
    )
    store = tmp_path / "snapshots/qwen3.8/abi/data/qwen-chat-cache-v1/a"
    store.mkdir(parents=True)
    (store / "chat.json").write_text('{"id":"a","generation":"x"}')
    proc = subprocess.run(
        [sys.executable, "-I", "-", "revisions", "qwen3.8", str(root)],
        input=kv.probe_source(),
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert (
        json.loads(proc.stdout)["qwen3.8"]["revision"]
        == kv.deployment.legacy_revision(root)["revision"]
    )

    run = subprocess.run

    def local_python(command, **kwargs):
        if command[0] != "ssh":
            return run(command, **kwargs)
        remote = shlex.split(command[-1])
        assert remote[:2] == ["python3", "-"]
        return run([sys.executable, "-I", *remote[1:]], cwd=tmp_path, **kwargs)

    monkeypatch.setattr(kv.subprocess, "run", local_python)
    assert kv.clean_remote([], {}, False) == {
        "dry_run": True,
        "entries": [],
        "errors": [],
    }
    args = Namespace(
        cache_root=str(root),
        abi=None,
        verify=False,
        no_sessions=True,
        stale_after=300,
        sessions_root=[],
        host="ai",
    )
    # Missing OS tools should only make drive health unavailable.
    monkeypatch.setenv("PATH", str(tmp_path))
    for host in ("ai", "local"):
        assert kv.drive_probe(host)["available"] is False
        args.host = host
        report = kv.legacy.collect(args)
        assert report["model"] == "legacy"
        assert report["expected_abi"] == "a" * 64
        assert report["drive"]["available"] is False
