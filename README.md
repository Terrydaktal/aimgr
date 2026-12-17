# aimgr

The manager on the AI host routes model requests, allocates GPU capacity and coordinates model changes. Pi, image processing clients and transcription tools share the loopback gateway on port 18000. The `aimgr` command sends administrative requests to a separate user-owned socket at `$XDG_RUNTIME_DIR/aimgr/control.sock`.

## Source layout

```text
~/Dev/
├── aimgr/
│   ├── configs/       models.json and profiles.json
│   ├── gateway/       HTTP gateway, host control client and desktop CLI
│   ├── llm_cache/     desktop cache commands, dashboard, session metadata and indexes
│   ├── workers/       adapters, chat handover, host locks and service lifecycle
│   ├── scheduler/     queue, GPU admission and memory limits
│   ├── telemetry/     hardware, cache, inference, request counters, events and retention
│   ├── deployment/    systemd user services and tunnel
│   ├── tests/         CPU-only integration and policy checks
│   ├── registry.py    compile the model registry and export client pins
│   └── deploy.py      package, check and install an allowlisted release
└── inference/         engine sources, worker implementations and measurements
```

The deployer packages the grouped source files as regular files in a standalone release. Set `INFERENCE_ROOT` if the engine repository is elsewhere. Deployment requires an engine checkout with the current chat release manifest, worker sources and vision lockfile.

### Boundaries with inference

| Component in aimgr | Responsibility | What stays in inference |
| --- | --- | --- |
| `llm_cache/` | Parse commands, match desktop and guest sessions, render the dashboard and coordinate maintenance | Read and validate Radiance stores, account for physical objects, execute snapshot operations and audit engine memory |
| `workers/host_control.py` | Inspect services and containers, read host resources, lock the GPU and record detached operations | Check pinned engine identities, warm up Radiance, gate admission and flush snapshot tails before shutdown |
| `telemetry/pi_client.py` | Consume the manager stream and publish Pi sensor and cache files | The Pi launcher supplies its authenticated SSH tunnel. The Radiance probe decodes scheduler and cache state. |

The release includes the manager host code and the engine adapters it needs. The vLLM probe runs from `engines/radiance_cache_residency.py` inside that release. The desktop CLI, session indexes and Pi subscriber stay on the desktop. Existing GPU lock names and operation records are shared with earlier releases.

## Desktop commands

Install the desktop client from this checkout. Keep the inference checkout
beside it or set `INFERENCE_ROOT` to its location for cache commands.

```sh
mkdir -p ~/.local/bin
ln -s "$PWD/gateway/desktop.py" ~/.local/bin/aimgr
aimgr
aimgr status qwen4
aimgr llm cache list
aimgr tunnel status
```

| Command | What it does |
| --- | --- |
| `aimgr` or `aimgr overview` | Display GPU use, worker names, queues and startup progress |
| `aimgr status`, `aimgr health` | Read all worker details as JSON, optionally for one worker |
| `aimgr current` | Show the current chat backend |
| `aimgr metrics`, `aimgr telemetry` | Read counters or current samples |
| `aimgr start WORKER`, `aimgr stop WORKER` | Control a worker. The aliases are `load` and `unload` |
| `aimgr drain WORKER`, `aimgr resume WORKER` | Close or reopen admission for new requests |
| `aimgr usage [WORKER]` | Show application request counts, GPU time estimates and sampled worker memory since manager startup |
| `aimgr flush qwen38` | Publish buffered Qwen3.8 snapshots |
| `aimgr llm cache` | Open the local cache dashboard. Use `status`, `list`, `show CHAT`, `verify CHAT`, `watch` or `audit` |
| `aimgr llm cache clear --model all` | Preview clearing all disk snapshots. Use `qwen4` or `qwen3.8` to select one model. Stop the selected workers before repeating with `--apply`. Pi history and model weights are preserved. |
| `aimgr llm cache delete CHAT_ID --model qwen4` | Preview removing one snapshot by full ID, preserving Pi history and other chats. Also accepts `qwen3.8`. |
| `aimgr llm cache gc --model qwen4` | Find unpublished objects. Stop the worker before adding `--apply`. |
| `aimgr llm cache dedupe --model qwen3.8` | Preview identical compressed files. Offline maintenance also runs every 30 minutes on ai. |
| `aimgr llm cache clean` | Preview recognised test caches and orphaned legacy Qwen4 labels. Add `--apply` to remove eligible files. Qwen4 can stay loaded while idle. Qwen3.8 needs an unlocked store. Pi transcripts are preserved. |
| `aimgr tunnel` | Show the desktop tunnel status. Use `status`, `start`, `stop` or `restart` |

The desktop sends worker requests as JSON over SSH to the AI host's
`aimgr request` command. It reuses the SSH control socket when available and
can open an independent SSH connection when the tunnel is down. On the AI host,
`aimgr` talks directly to the manager's private socket.

The desktop-only `tunnel` command controls the local user service. Stopping or
restarting it interrupts clients sharing port 18000. The desktop-only `llm cache`
command uses engine adapters from `inference/src/qwen_r9700_lab/` and local
Pi session metadata. Both `aimgr llm cache --help` and the vLLM help work
with aimgr alone. The alias `aimgr cache` accepts the same commands and options.
Legacy launchers in inference delegate to this checkout. Set `AIMGR_ROOT`
when those launchers use a different directory layout.
`aimgr llm cache verify CHAT` explains disk compatibility and shows
current prompt reuse when Pi or the worker can confirm it.
`aimgr llm cache audit` checks the deployed stores independently of live
telemetry and reports findings with exit code 1. Run `aimgr llm cache --help` for
filters and `aimgr llm cache vllm --help` for Qwen3.8 maintenance operations.

## Request and deployment flow

1. `gateway/control.py` sends an operator request to the private socket. `gateway/gateway.py` also accepts client requests through the local tunnel.
2. `scheduler/scheduler.py` queues work. `scheduler/resources.py` checks the requested device against the registry and live capacity.
3. `workers/adapters.py` interprets worker status, `workers/lifecycle.py` controls the units and `workers/chat_backend.py` handles chat transitions. `telemetry/maintenance.py` records events and protects retained releases.
4. For a changed release, update the profiles and pinned inputs under `configs/`. Run `python3 registry.py --sync-client` after changing chat pins. This refreshes the client configuration in the engine checkout. Run tests before deploying.
5. `deploy.py` consumes the registry, worker files, locked dependencies and unit templates. It produces a hashed archive, verifies its contents on the host, prepares the environments and checks unit definitions. Activation requires a quiet gateway. It restarts only the manager and keeps the previous release.

```sh
cd ~/Dev/aimgr
UV_CACHE_DIR=/data/.cache/uv uv run --frozen python -m pytest -q
python3 deploy.py --prepare
ssh ai aimgr overview
python3 deploy.py --keep-releases
ssh ai aimgr current
ssh ai aimgr health qwen4
ssh ai aimgr telemetry
```

Use a normal `python3 deploy.py` deployment to run retention after activation. Installed manager releases live under `~/.local/share/aimgr/releases/` on the AI system drive. The shared worker and its locked environment have separate IDs in `vision-release.json`. Their release trees are under `/mnt/ai-nvme/shared/{services/vision,runtime/vision-rocm}/`. Units pin absolute paths to release directories. Models stay under the corresponding workload on the AI drive. Both shared directories keep `current` and `previous` release links. The `containers/` tree holds Podman storage.

For a manager rollback, use the saved previous release directory on the AI host and run its own `python3 deploy.py install --keep-releases` when the gateway is idle. Verify hardware and engine paths before crossing a storage migration. The engine checkout documents the Qwen release layout and data ABI in `docs/RELEASE_LAYOUT.md`.

## Verification

Run `uv run --frozen python -m pytest -q --standalone` to exercise the real gateway, GPU policy, scheduler and telemetry using simulated engine lifecycle data. With the matching sibling engine checkout, omit `--standalone` to also validate the client pins, deployment archive and tamper detection. The inference workflow checks out an exact manager commit. It tests the shared model identity and sensor API against the selected engine. Earlier engine versions without the vision runtime use standalone tests.

The desktop SSH unit lives in `deployment/aimgr-tunnel.service`. Link it with `systemctl --user link "$PWD/deployment/aimgr-tunnel.service"`, reload user units and enable it with `systemctl --user enable --now aimgr-tunnel.service` on the desktop. It forwards the loopback endpoint and exposes a user-only SSH control socket. The AI host runs `aimgr.service`, reads `~/.config/aimgr/registry.json` and stores runtime history under `~/.local/state/aimgr/`.


## Shared inference clients

Pi, Diarise, tgbackman and Iris use the desktop user service
`aimgr-tunnel.service`. Its listener on `127.0.0.1:18000` forwards requests
over SSH to aimgr on the same loopback port on the AI host. The diary archive
controller already runs on the AI host and connects there directly.

| Client | Request | Application responsibilities |
| --- | --- | --- |
| Diarise | `POST /transcribe_segments` | Audio windows, overlap removal, resume checkpoints and SQLite |
| tgbackman | `POST /transcribe_segments` or `POST /transcribe_batch` | Grouping, content hashes, chunk offsets and sidecar transactions |
| Iris | `POST /v1/vision/{clip,face,paddle,ocr,minilm}` | Scanning, frame selection, rotations, search indexes and LanceDB |

`GET /v1/transcription/capabilities` returns the configured transcription
profile without loading a model. Use the worker status endpoint for live
readiness. Install the matching transcription-server with its batch API before
submitting Telegram batches. The manager owns the Whisper service unit and
enforces its 24 GiB RAM limit and zero swap allowance.

## GPU sharing and handover

Whisper needs exclusive access. After 30 seconds without a chat request,
aimgr can borrow the GPU from an idle Qwen worker. It checks the service
invocation, the engine queue and the worker's admission controls before
graceful shutdown. A busy engine can refuse. Qwen3.8 flushes its buffered
snapshot updates during shutdown. Qwen4 retains published disk checkpoints.
Both lose resident GPU and RAM state, so a restored chat can require prefill.

Pi calls `POST /v1/chat/resume?model=MODEL_ID` with no body before checking
readiness. A prompt waits for the active GPU batch to finish and takes
priority over queued work. A two-second grace period covers Pi's readiness
checks before submission. Only the chat temporarily displaced by aimgr is
automatically restarted. Manually stopped models stay stopped. Health and
telemetry checks never trigger a restore. Without a new prompt, aimgr returns
the GPU when its automatic Whisper worker expires after 60 idle seconds.
The name of the displaced worker survives a manager restart in
`$XDG_RUNTIME_DIR/aimgr-return-worker`.

A background request yields between audio windows or image batches. The
gateway retains queued input in bounded RAM and checks placement again after
a handover. CPU work can continue. A 120-second wait can return HTTP 503.
The application owns durable checkpoints and retries unfinished work.
The manager never replays completed requests or stores their input on disk.
`chat_yields` counts waits for chat availability per background worker.

The manager uses AMD KFD memory samples to raise a vision worker's admission
budget to its measured peak plus 12.5% when that exceeds the configured
minimum. The global 3 GiB reserve still applies. The worker's own allocator
limit is unchanged. Measured peaks are retained for the same model until
reboot in `$XDG_RUNTIME_DIR/aimgr-vision-peaks.json`. Use `aimgr status clip`
to compare `measured_peak_bytes`, `effective_budget_mib` and live placement.

## Resource accounting

`aimgr usage` groups requests by application and worker. `aimgr usage whisper`
limits the report to transcription. The same data appears in `aimgr metrics`
and the telemetry snapshot. The counters reset when the manager restarts.

- `gpu_slot_seconds` measures time spent serving GPU requests, split equally
  among overlapping requests. Queue waits and cold background startup are excluded.
- `estimated_gpu_busy_seconds` weights those intervals by sampled GPU utilisation.
  `sampled_seconds` shows coverage. Short requests and unrelated GPU activity
  can skew the estimate.
- `peak_worker_vram_bytes` records the highest observed resident worker memory
  during a request, including the shared model. It can be absent if no fresh
  sample was available. Do not add shared peaks across applications.
- `cpu_request_seconds` measures elapsed time for CPU workers.

## Bulk vision API

GET `/v1/vision/capabilities` returns the protocol and model revision without
starting workers. POST `/v1/vision/frames` with a JSON array of byte lengths,
newline, then the concatenated images. Check the returned packet SHA-256.
POST JSON with the opaque lease, unique zero-based indices and size to
`/v1/vision/{clip,face,paddle,ocr}/batch`. Correlate every response by index.
POST `/v1/vision/release` with the X-Frame-Lease header in a finally block.
Leases expire after five idle minutes; HTTP 410 requires a fresh upload.
The cache is RAM-only, limited to 128 MiB and 64 leases including uploads.
Keep lease tokens private. Use X-Aimgr-Profile: bulk for background batches.
Frames are counted separately from HTTP requests; see last_frames,
last_inference_ms, last_oom_reductions and vision_cache in telemetry.

## Telemetry

Run `aimgr telemetry` on the AI host for all workers or `aimgr telemetry qwen4` for one. Clients on the trusted host or desktop tunnel can use the same manager on loopback port 18000.

| Request | Result |
| --- | --- |
| `GET /v1/telemetry` | Current hardware, history status, gateway counters per worker, pending transitions, available Qwen4 performance counters and Qwen3.8 cache coverage count |
| `GET /v1/telemetry?detail=workers` | On-demand snapshot with device and lifecycle state per worker. Legacy standalone diary processes are reported only while holding the ROCm device. |
| `GET /v1/telemetry/stream` | Newline-delimited JSON with schema `urn:aimgr:telemetry:v1`. Apply each present hardware or cache field, retain omitted fields and expire fields set to null. |

The `workers` entries for audio and vision include `waiting_for` and per-client
`queued`, `active` and `requests` counters. The advisory `X-Aimgr-Client` label
accepts `diarise`, `tgbackman` and `iris`. Other values count as `other`.
Chat requests carrying Pi request or cache identifiers are attributed to
`pi`. Labels have no effect on scheduling.

The stream shares one GPU reader across subscribers. It samples temperatures, fan and VRAM at 4 Hz while subscribed and 1 Hz when idle. Full diagnostic readings are recorded once per second in two rotating 32 MiB files under `~/.local/state/aimgr/gpu-hardware/`. Only the manager should own the history lock. The writer holds an exclusive lock to prevent multiple samplers from appending to the same history.

The cache probe runs on demand for subscribers. The stream can include chat identifiers for cache attribution. Keep it on the trusted side of any guest relay. The summary excludes per-chat data. Neither endpoint records prompts, answers or media. Worker request counters cover forwarded POSTs and reset with the manager. First byte measures the first HTTP body chunk. Pi calculates token and tool timing locally. Native session-specific reads still use the gateway's worker routes.

The manager owns the hardware sampler and its tests. The inference repository owns the engine-specific cache probe. Deployment copies both into the hashed release. Stable protocol identifiers in historical GPU records and client profiles are preserved for compatibility.
