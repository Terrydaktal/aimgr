# Combined integration checks

This directory contains the test environment and compatibility checks for the former inference workspace. All implementations live in their owning repositories.

```text
aimgr/             API, deployment, Python server, telemetry, release and cache tools
image-inference/   SigLIP2, Buffalo, EasyOCR and PaddleOCR
text-inference/    MiniLM and CPU benchmarks
qwen3.8-r9700/     vLLM and Radiance, KFD analysis and round timing
qwen4-r9700/       Native Radiance, build qualification and native round captures
pi-client/         Client, launchers, profile installer and model configuration
inference/         Generated local paths for integration tests and archived launchers
```

## Recreate the test environment

From the parent of the six source checkouts run the following commands. The Pi checkout can also be in `~/repos/pi-client`. The setup command refuses to overwrite files or overlay an existing Git repository at `inference/`.

```sh
python3 aimgr/tools/link_workspace.py --legacy
python3 aimgr/tools/link_workspace.py --legacy --check
python3 aimgr/tools/check_publication.py
cd inference
uv run --frozen python tools/pi_fleet_profile.py check
uv run --frozen python -m pytest -q tests/test_link_workspace.py tests/test_inference_layout.py tests/test_qwen_release.py
```

The link tool uses the relative paths in `aimgr/tools/legacy-paths.json`. Each group lists the destination prefix, source prefix and paths under both. It excludes generated links from Git locally. The publication audit verifies link destinations, checks the source inventory and reports suspicious files. Pi's wider SDK tests also need its installed dependencies and Windows SSH Tools.

Use the owning checkout for Git commands. Keep local sessions, captures, build output and weights out of source control. Verify the private lab with `python3 aimgr/tools/reconcile_lab.py check --lab ~/tasks/qwen` from the parent directory.
