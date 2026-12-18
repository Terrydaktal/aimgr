# Qwen management tools

The manager inspects the two engines' distinct storage formats and coordinates maintenance. Each engine writes and restores its own snapshots.

| Source | Input and result |
| --- | --- |
| [kv_cache_store.py](snapshots/kv_cache_store.py) | Reads store metadata and release identities to report snapshot compatibility, storage and token coverage. |
| [kv_cache_clean.py](snapshots/kv_cache_clean.py) | Plans cleanup and applies selected actions while protecting active chats. |
| [kv_snapshot.py](snapshots/kv_snapshot.py) | Performs per-chat snapshot maintenance locally or through the SSH helper. |
| [qwen_release.py](releases/qwen_release.py) | Records and verifies runtime and service files, then selects a matching pair with rollback support. The build command delegates to Qwen4's native driver. |

The [Radiance adapter](../../src/qwen_r9700_lab/radiance_backend.py) checks readiness, admission and snapshot flushing. Build checks and GPU captures are maintained in the two engine repositories. See the [integration guide](../../verification/README.md) for test setup.
