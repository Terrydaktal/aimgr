"""Allow testing aimgr independently of a particular engine checkout."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture(autouse=True)
def isolated_control_socket(monkeypatch, tmp_path):
    # Never route a unit test through the developer's running tunnel.
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "test-runtime"))


def pytest_addoption(parser):
    parser.addoption(
        "--standalone",
        action="store_true",
        help="Use test engine inputs and exclude release integration checks",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "engine: requires the matching inference checkout"
    )


@pytest.fixture(autouse=True)
def standalone_engine(request, monkeypatch):
    if not request.config.getoption("--standalone"):
        return
    if request.node.get_closest_marker("engine"):
        pytest.skip("Release verification requires the matching inference checkout")

    # Only substitute the external engine boundary. Exercise the actual
    # registry, resource policy, lifecycle adapters, HTTP and scheduling code.
    def contract(root, pin, *, profiles):
        return {
            "port": int(pin("REMOTE_PORT")),
            "model": pin("MODEL_ID"),
            "container": pin("CONTAINER"),
            "cache_root": pin("REMOTE_CACHE"),
        }

    backend = SimpleNamespace(
        LEGACY_ADAPTER="radiance-legacy",
        FLEET_ADAPTER="systemd-fleet",
        read_backend_profiles=lambda path: json.loads(path.read_text()),
        build_contract=contract,
        managed_service_state=Mock(
            side_effect=AssertionError("unexpected service access")
        ),
        resource_number=Mock(side_effect=AssertionError("unexpected GPU access")),
    )
    import registry

    # The standalone job has no qualified systemd unit. Test its mount
    # validation separately with the explicit release fixtures.
    if not (
        registry.checkout("QWEN4_ROOT", "qwen4-r9700")
        / "llm/qwen4/qwen4-radiance.service"
    ).exists():
        from pathlib import Path

        configs = Path(registry.__file__).parent / "configs"
        release = json.loads((configs / "profiles.json").read_text())["backends"][
            "qwen4"
        ]["release"]
        drive = json.loads((configs / "models.json").read_text())["drive"]
        monkeypatch.setattr(
            registry,
            "qualified_unit",
            lambda: (
                f"{drive}/llm/qwen/runtime/qwen4/releases/{release}/radiance:/opt/radiance/bin/radiance:ro "
                f"{drive}/llm/qwen/services/qwen4/releases/{release}/radiance.yaml:/etc/radiance.yaml:ro"
            ),
        )
    monkeypatch.setitem(sys.modules, "radiance_backend", backend)
    monkeypatch.setitem(
        sys.modules, "qwen_r9700_lab", SimpleNamespace(radiance_backend=backend)
    )
