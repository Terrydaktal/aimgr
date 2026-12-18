"""Compatibility import for aimgr's llm_cache.kv_cache_opsec."""

import sys

from ._aimgr import manager_module

sys.modules[__name__] = manager_module("llm_cache.kv_cache_opsec")
