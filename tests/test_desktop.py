"""Desktop dispatch tests must never contact a real service."""

import json
import subprocess

import desktop
import pytest


@pytest.fixture
def commands(monkeypatch, tmp_path):
    calls = []

    def invoke(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, b'{"workers": {}, "gpu": null}')

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(desktop.subprocess, "run", invoke)
    return calls


def test_default_overview_on_shared_ssh(commands, tmp_path, capsys):
    assert desktop.main([]) == 0
    ((cmd, kwargs),) = commands
    assert cmd[0] == "/usr/bin/ssh"
    assert cmd[cmd.index("-S") + 1] == str(tmp_path / "aimgr-tunnel/ssh")
    assert cmd[-2:] == ["ai", "~/.local/bin/aimgr request"]
    payload = json.loads(kwargs["input"])
    assert payload["action"] == "overview" and payload["target"] == "all"
    assert "Worker" in capsys.readouterr().out


@pytest.mark.parametrize(
    "action",
    [
        "current",
        "status",
        "health",
        "metrics",
        "usage",
        "telemetry",
        "start",
        "load",
        "stop",
        "unload",
        "drain",
        "resume",
        "flush",
    ],
)
def test_worker_request_is_data_only(commands, action):
    target = "worker with spaces; exit 1"
    assert desktop.main([action, target]) == 0
    ((cmd, kwargs),) = commands
    assert target not in " ".join(cmd)
    assert cmd[-1] == "~/.local/bin/aimgr request"
    payload = json.loads(kwargs["input"])
    assert payload["target"] == target
    assert payload["action"] == action
    assert kwargs["stdout"] is None


def test_start_options_and_passthrough(commands):
    assert desktop.main(["start", "face", "--if-free", "--device", "cpu"]) == 0
    assert json.loads(commands[0][1]["input"]) == {
        "target": "face",
        "action": "start",
        "device": "cpu",
        "if_free": True,
    }
    assert desktop.main(["request"]) == 0
    assert commands[1][1]["input"] is None


@pytest.mark.parametrize("action", ["status", "start", "stop", "restart"])
def test_tunnel_is_local_only(commands, action):
    assert desktop.main(["tunnel", action]) == 0
    ((cmd, _),) = commands
    assert cmd == [
        "/usr/bin/systemctl",
        "--user",
        "--no-pager",
        action,
        "aimgr-tunnel.service",
    ]


def test_reject_invalid_actions(commands):
    assert desktop.main(["tunnel", "restart", "other.service"]) == 2
    assert desktop.main(["tunnel", "disable"]) == 2
    with pytest.raises(SystemExit) as error:
        desktop.main(["invalid"])
    assert error.value.code == 2
    assert commands == []


def test_return_code_and_no_retry(monkeypatch):
    attempts = []

    def fail(cmd, **kwargs):
        attempts.append(cmd)
        return subprocess.CompletedProcess(cmd, 75)

    monkeypatch.setattr(desktop.subprocess, "run", fail)
    assert desktop.main(["start", "qwen4", "--if-free"]) == 75
    assert len(attempts) == 1


@pytest.mark.parametrize(
    "args", [["llm"], ["llm", "--help"], ["llm", "-h"], ["--help"]]
)
def test_llm_help_is_local(commands, capsys, args):
    assert desktop.main(args) == 0
    assert "aimgr llm cache" in capsys.readouterr().out
    assert commands == []


def test_unknown_llm_command_is_local_error(commands, capsys):
    assert desktop.main(["llm", "invalid"]) == 2
    assert "aimgr llm cache" in capsys.readouterr().err
    assert commands == []


@pytest.mark.parametrize("prefix", [["llm", "cache"], ["cache"]])
@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--model", "qwen4", "list", "--json"],
        ["verify", "chat name"],
        ["clear", "--model", "all", "--dry-run"],
        ["vllm", "audit"],
    ],
)
def test_cache_dispatch_preserves_args_and_exit_status(
    commands, monkeypatch, prefix, args
):
    received = []
    monkeypatch.setattr(desktop, "cache", lambda argv: received.append(argv) or 75)
    assert desktop.main([*prefix, *args]) == 75
    assert received == [args]
    assert commands == []


@pytest.mark.parametrize("prefix", [["llm", "cache"], ["cache"]])
def test_cache_missing_checkout_is_local_error(
    commands, monkeypatch, tmp_path, capsys, prefix
):
    monkeypatch.setenv("INFERENCE_ROOT", str(tmp_path))
    assert desktop.main([*prefix, "list"]) == 2
    assert "INFERENCE_ROOT" in capsys.readouterr().err
    assert commands == []
