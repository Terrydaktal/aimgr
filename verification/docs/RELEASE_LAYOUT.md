# Inference development and deployment

Keep source under version control. Keep a model directory portable by storing the weights, tokenizer, model configuration, templates and publisher metadata together. A new kernel build should leave those files and saved chat checkpoints untouched.

## Where a change belongs

| Change | Development location | Output on the AI host |
| --- | --- | --- |
| GPU scheduling, lifecycle, service templates and registry | `~/Dev/aimgr` | System drive in `~/.local/share/aimgr/releases/` and `~/.config/systemd/user/` |
| Cache commands, session matching and dashboard | `~/Dev/aimgr/llm_cache/` | Desktop only |
| Manager telemetry, resource sampling and service locks | `~/Dev/aimgr/telemetry/` and `~/Dev/aimgr/workers/host_control.py` | Manager release on the system drive. The Pi subscriber runs on the desktop. |
| Snapshot inspection and maintenance, Radiance warmup and admission | `llm/shared/snapshots/` and `src/qwen_r9700_lab/radiance_backend.py` | The manager bundles the controller and residency probe. Desktop readers send engine-specific inspections over SSH. |
| HIP kernels, patches, host instrumentation, tests | `~/Dev/<engine>-r9700/llm/<engine>/` | Compiled binaries in `runtime/<engine>/releases/<id>/` |
| Engine settings, scripts and adapters | `~/Dev/<engine>-r9700/llm/<engine>/` | `services/<engine>/releases/<id>/` |
| Instrumentation required on every request | `instrumentation/production/` under the engine | Matching engine release |
| Temporary probes and parity experiments | `instrumentation/diagnostic/`, `experiments/` | Separate build workspace, captures in `diagnostics/` |
| Analysis and reproducible measurements | `diagnostics/`, `benchmarks/` | Private captures, datasets and runs on the AI drive. Only reviewed summaries go in Git. |
| Client telemetry and UI | `~/repos/pi-client` | Installed client |
| CLIP, OCR, face and text workers | `image-inference/{clip,ocr,face}/` and `text-inference/minilm/` with a [common Python worker](../runtime/python-workers/) | Workload services on the AI drive |
| Transcription worker development | `~/Dev/speech/transcription-server` | `/mnt/ai-nvme/transcription/services/` |

The engine directories own their sources. Older paths under `radiance/` and `runtime/radiance/` are relative compatibility links for release inventories and archived workflows. The two engine directories are independent. The legacy `runtime/radiance/qwen4-native` path points directly to Qwen4. New code should use `llm/qwen4/` directly. Run tests from the checkout root. The archived lab at `~/tasks/qwen` retains its original fixtures and compatibility links.

## AI drive

```text
/mnt/ai-nvme/llm/qwen/
├── models/
├── runtime/{qwen3.8,qwen4}/{releases/<id>,current,previous}
├── services/{qwen3.8,qwen4}/{releases/<id>,current,previous}
├── cache/{qwen3.8,qwen4}/
├── snapshots/{qwen3.8,qwen4}/
├── diagnostics/{captures,traces,profiles,dumps}/
├── benchmarks/{datasets,runs,results,evidence}/
├── logs/{qwen3.8,qwen4}/
└── state/{deployments,migrations,qwen3.8,storage-archive}/
```

Each release pair has identical `build-manifest.json` records. Both include the file hashes for the runtime and service, excluding Python bytecode. The Qwen3.8 record includes the pinned image, source revision, module and kernel hashes and both ABIs. The Qwen4 service pins the executable, libraries, profile and any separate snapshot reference. Preserve the reference binary and its original modification time even when retiring older deployments.

Historical records distinguish recovered build details from observations. Embedded ELF comments identify the available compiler and linker versions. Missing historical inputs are unknown. A historical service directory containing only a profile and checksums is evidence only. A launchable rollback also needs a matching unit.

## Build, check and promote

For Qwen4 follow the [Radiance 2.10.1 preparation and build procedure](../llm/qwen4/upstream-2.10.1/README.md). Start with a clean archive of the pinned revision. The five patches, ABI 51 plugins and runtime manifest form one release. The [live receipt](../benchmarks/results/qwen4-2101-live-20261217.json) records the verified service, binaries and rollback ID.

The [2.6.0 patch series](../llm/qwen4/) targets a different tree. Keep its runtime, service, snapshot identity and plugins together for rollback. The priority preemption and draft-window disk experiments are outside both production series.

Set `release` to a new immutable release ID. Stage the runtime and service payloads, including the service's absolute `native.sha256`. Run the following on the host with the release tool available.

```sh
q=/mnt/ai-nvme/llm/qwen
python3 tools/qwen_release.py record "$q" qwen4 "$release" --build "$RAD_BUILD_WORKSPACE/build-gfx1201/build-manifest.json"
python3 tools/qwen_release.py verify "$q" qwen4 "$release"
```

For Qwen3.8, use `record "$q" qwen3.8 "$release"` with its service ABI and matching module directory in place. The engine deployment must update the service, registry and client pins together. Verify readiness before selecting the release. `select` checks both trees, rotates `previous` and updates the two `current` pointers under a lock. It does not restart a service or redirect a running process.

```sh
python3 tools/qwen_release.py select "$q" qwen4 "$release"
```

## Recovery and data

For rollback verify the previous pair, restore its pinned unit and matching manager configuration during an idle period, check health and then update the pointers. Across the December 15 layout migration, the old Qwen3.8 launcher expects cache and writable data below its runtime root. Before launching that older version, restore the original payload from `state/deployments/qwen3.8/historical/pre-layout-payload`, the cache directories and state entries recorded in `state/migrations/layout-20261215/layout.tsv`. A host-side symlink to a sibling directory is insufficient for paths resolved inside a container. The previous manager release with the new layout can be restored independently.

The current Qwen3.8 host mounts state at `/cache` and supplies the runtime cache, immutable payload and snapshots as distinct submounts. The data ABI remains independent of the runtime ABI. Archive sets keep their checksum and file list beside them. The migration ledger maps each archive back to its original extraction directory. Preserve private diagnostics and benchmark inputs outside public releases.
