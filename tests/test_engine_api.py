"""Shared engine interfaces also available before the split into repositories."""

import importlib.util
import json
from pathlib import Path

import pytest

import registry


def test_radiance_model_identity_and_sysfs_protocol(tmp_path):
    source = registry.ROOT / "src/qwen_r9700_lab/radiance_backend.py"
    if not source.is_file():
        pytest.skip("Requires the inference repository")
    spec = importlib.util.spec_from_file_location("engine_contract", source)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    policy = json.loads(
        (Path(registry.__file__).parent / "configs/models.json").read_text()
    )
    assert engine.MODEL == policy["pins"]["MODEL_ID"]
    assert engine.SCHEMA == "urn:coherence:backend-control:v1"
    sensor = tmp_path / "mem_info_vram_used"
    sensor.write_text("1048576\n")
    assert engine.resource_number(sensor, 2**53 - 1) == 1048576
    assert engine.resource_number(sensor, 100) is None
