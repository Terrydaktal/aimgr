"""Old import paths must share module state with the manager CLI."""

import importlib

import pytest


@pytest.mark.parametrize("name", [
    "kv_cache", "kv_cache_index", "kv_cache_opsec", "radiance_cache_cli",
    "radiance_cache_live", "radiance_cache_inventory",
])
def test_cache_imports_delegate_to_aimgr(name):
    compat = importlib.import_module(f"qwen_r9700_lab.{name}")
    assert compat is importlib.import_module(f"llm_cache.{name}")
