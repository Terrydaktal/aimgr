# Development and the private lab

The combined inference checkout has been retired. The development repositories are `aimgr`, `pi-client`, `image-inference`, `text-inference`, `qwen3.8-r9700` and `qwen4-r9700`. Run `python3 aimgr/tools/link_workspace.py --legacy` from their parent to create the optional combined test paths in `inference/`. Keep the private `qwen` lab separate. Its fixtures, captures and historical experiments stay private.

## Source and data locations

| Location | Purpose |
| --- | --- |
| `src/qwen_r9700_lab/` | Cache, telemetry, conformance and diagnostic Python modules |
| `llm/qwen3.8/`, `llm/qwen4/` | Active serving sources and pinned backend contracts |
| `llm/shared/` | Snapshot operations, native profile defaults, release verification and instrumentation |
| `images/clip/`, `images/face/`, `images/ocr/`, `text/` | Model implementations and dependency locks for independent Python workers |
| `~/Dev/aimgr` | Worker profiles, deployment, scheduling, telemetry and cache commands |
| `experiments/radiance-public/` | Correctness probes, performance drivers and historical paths |
| `~/repos/pi-client` | Pi extensions, tool integrations, SDK patches and client tests |
| `integrations/pi/`, `scripts/` | Managed backend profiles and Coherence launchers |
| `tests/` | CPU regressions and synthetic Pi integration tests |
| `tools/` | Packaging, publication checks, documentation rendering and lab reconciliation |
| `benchmarks/results/` | Publishable aggregate measurements, never chat contents |
| Private lab `artifacts/` and retained archives | Captures and private fixtures; pass their paths explicitly to benchmark drivers |

## Installed Pi clients

`pi-client`'s `integrations/pi/client-manifest.json` defines the SDK pin, ordered patches,
shared extensions and prompt resources. Each client inventory includes its
own operating prompt. Desktop search tools and Opsec's guest adapters are
added by their respective launch profiles.

Pi owns its launchers under `launchers/radiance/`. The managed launcher uses its enclosing checkout unless `COHERENCE_PI_CLIENT_ROOT` selects a different client source. Check the selection with `scripts/pi-client-source-root`. aimgr exports the profile to Pi and supplies host helpers. The deployed SDK and saved sessions keep their original locations.

The desktop and Opsec Pi builds package their Windows transport from
`~/Dev/pi-windows-tools`. Set `PI_WINDOWS_SSH_TOOLS_ROOT` to use a different
absolute path. The installed profile records a hash for the transport and loads
that file alongside Pi's tool adapter.

Hosted verification checks out the repository in `PI_CLIENT_REPOSITORY` at the
exact commit in `PI_CLIENT_COMMIT`. Set these Actions repository variables to
an `owner/repo` name and a full 40-character commit SHA. For a private dependency,
configure `PI_CLIENT_READ_TOKEN` with read access for trusted branch runs.
The desktop and CPU integration jobs also require `WINDOWS_SSH_TOOLS_REPOSITORY`
and `WINDOWS_SSH_TOOLS_COMMIT`. The gates fail when a required pin is missing or
the checked-out commit differs. Update the repository and commit pair when
qualifying a different dependency revision.

`scripts/install-pi-coding-agent` installs the patched SDK and activates a
verified desktop profile under `~/.local/share/qwen-r9700/pi/desktop/current`.
Run `scripts/install-pi-client-profile` for a profile-only update. The installer
and launcher resolve the same managed directory. Use `--staging --install-root`
with an isolated directory for a profile outside the managed installation.
`pi-remote-qwen-radiance --no-install` uses the existing SDK and refreshes
desktop client files and bundled tool dependencies on launch and `/restart`.
The standalone `pi` command retains
its regular Pi configuration. Opsec's bundle
installer activates the equivalent guest files under
`~/.local/share/qwen-r9700/current` inside the VM.

The operating prompts live under `pi-client`'s `integrations/pi/prompts/` in
`qwen-radiance-desktop-operating-prompt.md` and
`qwen-radiance-opsec-operating-prompt.md`. Use `/restart` in desktop Radiance Pi
to load prompt edits in the same chat. For Opsec changes, rebuild and stage its
bundle before reopening Pi. Client installation and backend lifecycle are independent. The
existing GPU serving profile and the portable Coherence profile each have a
pinned runtime and snapshot identity.

The SDK patch entry points keep the ordered, hash-checked installation and
upgrade paths. Edit terminal layout and rendering in the presentation helpers,
and session or generic compaction behaviour in the session helpers. Radiance
provider projection, receipt handling and cache-aware handoff live in their own
helpers. `qwen-response-receipts.mjs` binds provider measurements to session
entries. `qwen-response-metrics.mjs` collects and aggregates turn and block timings.
Both client packages discover and verify their patch helpers through
`client-manifest.json`.

The Pi receipt CI job installs Pi with the desktop installer and tests the
rendered footer, spinner, tool cards and end-of-turn lines. It checks timing,
counts, padding and indentation during streaming and after session replay.
A skipped test fails this job. The workflow saves the test report and the Pi
build manifest together.

## Model and backend boundaries

| Work | Owner |
| --- | --- |
| Transcript, editor, scrolling, tool display, response metrics and context policy | Shared Pi SDK patches and extensions. A model change uses the same session and rendering code. |
| Backend discovery, telemetry and prompt counting | `integrations/pi/pi-backends.mjs` binds capabilities to configured providers. Backend adapters authenticate connections and translate incoming counters and phases. Shared Pi code renders those observations. |
| Compaction | Shared Pi context projection, summary lifecycle and progress. A backend can provide its own summary request observations. The Qwen3.8 checkpoint path also supplies its prefix-preserving handoff. |
| Chat scheduling | `src/qwen_r9700_lab/chat_scheduling.py` defines the vLLM answer policy. Native Radiance uses the same lease protocol and response-boundary rules through its own scheduler. The serving engine owns request admission and cache movement. |
| Snapshot preview and storage | Shared Pi prompt projection and preview validation. Each backend supplies its own matching endpoint, cache layout, snapshot identity and restore implementation. |
| Model execution and performance | Weight conversion and quantization, tokenizers and templates, graph and kernel implementations, KV/recurrent-state layout, and speculative decoding belong with the serving model and runtime. |

### Add a model served by native Radiance

`llm/shared/pi-fleet-policy.json` supplies the inactivity `ttl: 0s`,
`park: unload`, one generation slot (`max-num-seqs: 1`) and answer scheduling
(`coherence-chat-scheduling: true`) for every native Pi fleet profile. The
runtime and Pi implement cache preview, scheduling handover and the reporting
of token counts. Qualify these behaviours against the candidate service.

1. Add a `systemd-fleet` entry to `configs/profiles.json` in aimgr.
   Run `python3 registry.py --sync-client` there to refresh the generated
   `integrations/pi/backend-lifecycle.json` in pi-client.
   Its key is the backend name, such as `qwen4`. The renderer takes the exact
   advertised model ID from `model` and the remote API port from `port`. Set
   the provider, user systemd unit, container, image digest and `localPort`
   for the tunnel. Set `release` to the pinned worker release directory name
   and match `contextWindow` to the serving context limit. Give the unit its
   own hardware bindings, weights mount and private snapshot directory on the GPU host.
2. Put model-specific serving settings in
   `llm/<backend>/model-settings.json`. Use the Qwen4 file
   as an example for the weights path, context length, KV geometry, draft
   window and cache budgets. Keep fleet policy in the shared file.
3. Render the service YAML from the Coherence root and check it before
   deployment. `render` writes YAML to standard output. `check` with no
   arguments checks every registered native profile. To check a staged or
   installed YAML, pass the backend name and the actual file path. These
   examples use Qwen4. Run the last command from the checkout on the GPU host,
   or pipe its actual file into `check qwen4 -`.

   ```sh
   uv run python tools/pi_fleet_profile.py render qwen4 > llm/qwen4/radiance.yaml
   uv run python tools/pi_fleet_profile.py check
   uv run python tools/pi_fleet_profile.py check qwen4 "/mnt/ai-nvme/llm/qwen/services/qwen4/releases/mixed-prefill-e373b946801bf32e/radiance.yaml"
   ```

4. Install `tools/check_pi_fleet_config.py` and the shared
   `llm/shared/pi-fleet-policy.json` under
   `~/.local/share/qwen-r9700/pi-fleet-policy/` on the GPU host. The
   service's `ExecStartPre` runs this checker with Python 3 and PyYAML against
   the same YAML mounted into the container. Include the pre-start check in
   each managed native service. Run it against a staged file before a manual
   hot reload, which bypasses systemd startup.
5. Set `modelFile` in the registry to the filename of the Pi models JSON in
   `integrations/pi`. Use the same provider and model ID, with
   `http://127.0.0.1:<localPort>/v1` as the base URL. Set the context window,
   token limit and chat-template options there. Run
   `scripts/install-pi-coding-agent` to publish the local profile.
6. With the service available through its tunnel, run the read-only runtime
   check against the fleet base URL. For Qwen4 on its registered local port,
   run `uv run python tools/check_pi_fleet_runtime.py qwen4 --base-url http://127.0.0.1:18084`.
7. Before promoting a candidate with the Qwen4 native artifact layout, verify
   its CPU and hardware receipts for the exact Pi and worker pair.
   [Native promotion evidence](../llm/qwen4/README.md#candidate-promotion-evidence)

For a backend with a different wire protocol, register a local Pi extension
through `registerPiBackend`. Declare its API, endpoint and capabilities, then
map its measurements to the shared progress and cache observations. The
desktop GPU controller needs an adapter when a backend has a different
service control or readiness protocol.

Snapshot reuse requires a matching backend format, model identity and token
prefix. Check queueing, snapshot verification and restore, compaction, and
continuation through the new engine's normal entry points. The Qwen3.8
scheduler supports answer priority at response boundaries and safe
mid-response handover. The native scheduling endpoint advertises level 1 for
response-boundary handover and level 2 when the running service also supports
mid-response handover. Readiness checks accept either maximum and verify the
two-second tool grace. Qualify mid-response handover with competing chats on
the candidate service before promoting it.

The Qwen3.8 candidate binds priority to an answer owner and a fresh nonce for
each inference. The stable chat ID still identifies the cache bank. Two Pi
windows can therefore share cached context without sharing a priority lease.
The legacy controller acquires an idle admission fence from the worker's
private control socket before flushing snapshots or stopping the service.
If the worker cannot acknowledge this fence, lifecycle control reports the
failure and leaves that worker running. Qualify the client and backend together.

Files present only in the lab remain there. Historical launchers are not a new
release path. The legacy `pi-remote-qwen-radiance` launcher retains its remote
host, deployment and cache ABI; the portable Coherence launcher uses its own
deployment. Both select the backend container explicitly for telemetry.

For rare round stalls, use the bounded [cache-job recorder and correlation
tool](CACHE_ROUND_DIAGNOSTICS.md). It records cache/lock/GC timings without
adding GPU waits and retains numeric evidence only.

The legacy launcher's `--no-backend-start` mode authenticates the pinned backend
files on the GPU host and the running container. Local edits to backend source
are not loaded by that mode and do not prevent attaching to the deployed release.
Starting a backend also requires the local backend sources to match their release
manifest. Both modes still authenticate the local ABI contract and Pi dependencies.

The backend controller runs startup inference warmup before reporting the
worker ready. Pi launches share that warmup under a host lock. If the engine
was started directly, the first Pi launcher can run the same check. The result
is recorded in the GPU host's private `$REMOTE_CACHE/startup-warmup/` directory.
Subsequent launches reuse it while the container, engine process, model,
runtime ABI, configuration and warmup policy match. Health, model identity and
authenticated-release checks still run on every launch.

Backend restarts also preserve AITER native extensions through `AITER_JIT_DIR`
under `/cache/runtime/<runtime-ABI>/aiter-gfx1201`. `AITER_ROOT_DIR` does not
select this cache in the pinned AITER version. Keeping its compiled core inside
the disposable container previously caused a 19.7-second rebuild during a
130.5-second startup. The startup-only launcher change retains the runtime/data
ABIs and the existing vLLM, Inductor and Triton caches. A new ABI or GPU
architecture uses a separate AITER cache; its first start must populate it.
On 16 November, two restarts measured 103.9 and 101.8 seconds to backend
readiness, with no AITER rebuild and the existing AOT cache reused. The first
used an unchanged extension copied from the running release; the second reused
it after container removal. These historical timings end at HTTP readiness,
before inference warmup.

For the current Qwen model, interrupted reasoning and prose remain in the next
request and compaction input. The transcript still records the attempt as aborted.
Unexecuted tool calls are removed from that request-only copy, with no invented
tool results. Explicit `/context` exclusions and `/purge-thinking` still apply;
failed requests and other models retain Pi's normal discard behavior.

During Radiance compaction, **Esc cancels** and retains the original active
conversation. **Alt+C finishes now** by stopping the current checkpoint stream and
using the summary text already generated. It sends no replacement inference
request. This explicit user cutoff may leave an incomplete summary; it does not
claim that generation finished naturally. The progress display shows
`Esc cancel · Alt+C finish now` while cutoff is available, and Esc remains available
while saving. Repeated Alt+C presses send no additional requests. The normal
snapshot flush, conversation commit and old-snapshot retirement ordering still
applies; the original conversation remains authoritative until commit succeeds.

Normal compaction now appends a bounded plan, source-linked continuity evidence,
fresh Git state, relevant file contents and recorded task handles, and protects
complete tool groups in its recent tail. Loaded project instructions remain in
Pi's separate system prompt. It still makes one checkpoint inference request and preserves the existing
provider prefix. `/context` and thinking exclusions are applied before memory
extraction. Alt+C keeps its exact partial text, with memory stored only in metadata.
See [COMPACTION_MEMORY.md](COMPACTION_MEMORY.md) for budgets, CPU/SDK checks,
known limits and activation.

The shared [plan extension](PLAN_MODE.md) stores structured state in the selected
session branch. `/plan` enters read-only planning; `/plan execute` resumes
implementation. Normal execution can maintain a plan through `manage_task_plan` without
visible plan-file reads. Both host launchers and the Pi-opsec bundle load it.

### Deployed inference services on ai

Keep the source checkout, installed user units and shared GPU lifecycle controls on the system drive. Deploy the server files under `/mnt/ai-nvme/llm/qwen/services/` on the AI drive. The [service layout receipt](../benchmarks/results/radiance-services-20261215.json) records the Qwen3.8 paths and hashes. See [release layout](RELEASE_LAYOUT.md) for build receipts and rollback.

Qwen3.8 runs `services/qwen3.8/releases/disk-preview-ba6bfca23e1f1b1d/launch_public_clean_snapshot_server.sh` with its matching service modules and snapshot ABI. The launcher mounts the versioned runtime payload read-only. Writable state, compilation caches and saved checkpoints have independent roots in `state/qwen3.8`, `cache/qwen3.8` and `snapshots/qwen3.8`.

Qwen4 uses a [service profile and separate native release](../llm/qwen4/README.md). Reload the user manager after updating its unit. Check the loaded working directory with `systemctl --user show -p WorkingDirectory qwen4-radiance.service`.

## Development, verification and publication

1. Edit Coherence directly. Run focused CPU tests here with
   `UV_CACHE_DIR=/data/.cache/uv uv run pytest tests/test_NAME.py`.
   Pi extension tests use `node --test tests/test_NAME.mjs`; installed-SDK tests
   use the pinned Pi runtime and synthetic providers.
2. Build and qualify the candidate using [BUILDING.md](BUILDING.md) and
   [VERIFICATION.md](VERIFICATION.md). Keep private inputs in the lab. Record the
   actual source, configuration and runtime-artifact hashes with the results.
3. Organize reviewed changes into logical commits in this checkout. There is no
   source port back from the lab. A commit/squash changes Git identity; it does
   not establish a new GPU qualification. Reuse evidence only when its complete
   tested source, configuration and binary identities still match.
4. Publish the already qualified runtime artifact with its manifest. Rebuilding
   or changing a dependency/configuration requires the applicable verification;
   source similarity alone does not make it the tested binary.

Linking source does not replace modules already loaded by a running backend or
Pi process. Normal deployment/restart and Pi reload rules still apply.

For a full benchmark refresh, use the [shared capture suite](BENCHMARK_SUITE.md).
It supplies the coding, chained-workload and histogram views from the existing
stage controls, preserving the paired measurements needed for the stage residual.

## Maintaining compatibility links

`tools/reconcile_lab.py` checks links retained by an archived lab:

```bash
python tools/reconcile_lab.py check --lab ../qwen
```

For a reviewed list of redundant paths, run
`python tools/reconcile_lab.py retire --lab ../qwen --list PATHS`. Each line
names one Coherence mirror link relative to the lab. The command records those links under
`~/.local/state/vllm-coherence/reconciliation/` and switches the lab to archive
mode. Archived labs reject full mirror plans, so new Coherence files stay in
their source checkout. To recover paths from a receipt, run
`python tools/reconcile_lab.py restore --manifest RECEIPT`.
