"""Allow testing aimgr independently of a particular engine checkout."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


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
    monkeypatch.setitem(sys.modules, "radiance_backend", backend)
    monkeypatch.setitem(
        sys.modules, "qwen_r9700_lab", SimpleNamespace(radiance_backend=backend)
    )
