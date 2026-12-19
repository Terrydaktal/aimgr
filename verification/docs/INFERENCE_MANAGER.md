# aimgr inference manager

Pi uses one OpenAI-compatible chat endpoint on the desktop. The SSH tunnel forwards it to the manager on the GPU host. The manager selects the worker by exact model ID. Background requests can start image, text or transcription services. Only an explicit control operation can switch chat engines.

```text
Desktop
  Pi and other local clients
    http://127.0.0.1:18000/v1/chat/completions
    aimgr-tunnel.service (SSH to ai)
AI host
  aimgr.service on 127.0.0.1:18000
    Qwen4 native Radiance      8084   GPU
    Qwen3.8 vLLM Radiance      8080   GPU
    Whisper large-v3           5001   GPU
    SigLIP2 image embeddings  18101   ROCm or CPU
    EasyOCR English           18102   ROCm or CPU
    Buffalo L faces           18103   ROCm or CPU
    PaddleOCR detection       18104   CPU
    MiniLM text embeddings    18105   ROCm or CPU
  ~/.local/bin/aimgr
    $XDG_RUNTIME_DIR/aimgr/control.sock
    lifecycle.py and systemd user services
```

## Operating the host

Run these commands on the desktop. `overview` prints a table. The other commands print JSON. The management socket is private to the AI user. The HTTP listener is restricted to loopback, so other local processes can also reach inference. Keep it off public interfaces. The gateway disables access logging and records aggregate counters only. Each engine still owns its own logs and caches.

```sh
ssh ai aimgr overview
ssh ai aimgr status
ssh ai aimgr health qwen4
ssh ai aimgr metrics
ssh ai aimgr current
ssh ai aimgr start qwen4 --if-free
```

- `status` reports systemd and worker states separately. A cold or parked Qwen4 process can load on the first request. `current` is the stricter Pi probe for a verified resident chat model.
- `start` and `load` use the same worker startup operation. `--if-free` defers a conflicting GPU request. An explicit Qwen switch first verifies the destination release and refuses busy or unverified owners. The existing handoff code checks admission, drains snapshots and attempts to restore the previous owner after a failed startup. The native engine and the vLLM scheduler continue to manage priority and per-chat caches.
- `drain NAME` blocks new gateway posts and reports the number already admitted. Poll `metrics NAME` until active and queued both reach zero. `resume NAME` reopens admission. This gate lasts for the life of the manager. Direct worker connections bypass it. The Qwen adapters also check engine admission before shutdown.
- `flush qwen38` flushes snapshot tails without stopping the worker. Qwen4 flushes during graceful shutdown. It has no independent flush action here.
- `stop` and `unload` shut down a worker. Whisper can share the GPU with image and text workers. For manual switches, unload the chat worker before loading Whisper and stop a manually started Whisper worker before starting chat. The scheduler can borrow an idle chat's GPU automatically for transcription requests.

### Automatic scheduling

Send a normal POST to an image, text or transcription route. The gateway buffers the request in memory, joins the worker queue, checks readiness, starts the service if needed and forwards the request once. The first request includes startup time. Simultaneous requests share the same startup. A disconnect releases the queue slot and buffer. Any startup already issued to systemd finishes under manager supervision.

| Worker | Automatic start | Idle stop |
| --- | --- | --- |
| Qwen4 and Qwen3.8 | Pi controls model selection and service startup | Managed by the chat engine |
| Whisper | When its VRAM budget fits after chat handover | 60 seconds |
| CLIP, EasyOCR, face and MiniLM | GPU if admitted, otherwise CPU | 120 seconds |
| PaddleOCR | CPU only (PaddlePaddle CPU build) | 120 seconds |

The manager runs one background inference per worker and admits one background GPU inference at a time. New GPU work waits while chat requests are active through this gateway. A chat arriving during a background inference can start immediately. The manager does not interrupt an inference already running. CPU workers can run in parallel.

Each worker admits up to eight waiting requests. The gateway reserves up to 128 MiB in total for background inputs, including active requests. Full queues return HTTP 429. The 120-second admission deadline includes upload, queueing, GPU availability and startup. A timeout returns HTTP 503. A waiting chat takes priority when active GPU batches finish.

One image, one text and one audio batch may overlap. Use `aimgr gpu` for
live per-worker memory, execution and placement. The scheduling endpoint's
`handover.background_workers` lists all running background GPU workers.
The older `background_gpu` field only identifies the first one. See
[hardware verification](../../benchmarks/results/20261219-mixed.md) for
the mixed workload procedure and the isolated failure tests.

Only automatically started workers expire. The manager records their systemd invocation IDs under `$XDG_RUNTIME_DIR/aimgr-leases.json` and checks them again before stopping a service. Restarting the manager starts a fresh idle period. Explicit `start` pins even an already warm worker until `stop`. An explicit GPU switch can release idle automatic GPU workers early. Direct connections to individual worker ports bypass the queue and request accounting.

Check `ssh ai aimgr overview` for device placement, VRAM, queue depth, fallback reasons and idle time remaining. `metrics` exposes admission wait times, rejected requests, timeouts and buffered bytes. Tune the defaults in `~/Dev/aimgr/configs/models.json` and redeploy. The device checks in `scheduler/resources.py` also run from systemd startup guards. The gateway uses `scheduler/scheduler.py` for background admission and idle cleanup.

### Device selection for image and text workers

To keep a worker loaded, start it explicitly. Stop it when finished to release its memory. Substitute `clip` or `face` for `ocr` as needed.

```sh
ssh ai aimgr start ocr
ssh ai aimgr health ocr
ssh ai aimgr stop ocr
```

- The default `--device auto` prefers the R9700. Workers can join an idle, resident Qwen4 or a running Whisper service. A busy or changing Qwen4, an active Qwen3.8 or insufficient free VRAM selects CPU at startup. Check `fallback_reason` in the start response.
- Use `ssh ai aimgr start clip --device gpu` to require ROCm. A conflict returns `busy` with exit code 75. Retry when the card is available. Use `--device cpu` to leave the GPU free. Stop an existing worker before changing its device. Explicitly started workers stay on the selected device until stopped.
- GPU admission reserves 3 GiB of headroom plus unused worker budgets, including 10 GiB for Whisper before measured adjustments. Stop manually pinned GPU workers before switching chat models. CPU workers can stay running.
- Once ready, `status` and `health` report the actual device and runtime. GPU workers also report architecture, HIP version, allocated bytes and peak reserved bytes. Image decoding, alignment and result formatting use the CPU. Large OCR pages use overlapping tiles on the GPU, with text and link scores combined before grouping words.

### Automatic GPU reassignment

When a Python worker starts automatically on CPU, the scheduler checks again every 30 seconds while the worker is idle and has more than 30 seconds left before expiry. It checks the service invocation, chat activity, queue and GPU budget before restarting the worker on the R9700. Requests arriving during the switch wait for readiness. The manager restores CPU service if GPU startup fails. Reassignment preserves the original idle deadline. Pinned CPU workers stay on CPU.

`overview` displays real startup stages and time since service start when available. Python workers report device initialization, model loading and listener startup through systemd. The fleet adapter reports the engine state. The legacy adapter reads operation progress. Endpoints without detailed startup telemetry show a readiness check.

## Requests

```sh
curl -fsS http://127.0.0.1:18000/v1/manager/health
curl -fsS http://127.0.0.1:18000/v1/manager/workers
curl -fsS http://127.0.0.1:18000/v1/chat/health
curl -fsS http://127.0.0.1:18000/v1/chat/models
curl -N http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-uncensored","messages":[{"role":"user","content":"Hello"}],"stream":true}'
curl -fsS --data-binary @page.png http://127.0.0.1:18000/v1/images/ocr/recognize
```

The manager health check works even with all models stopped. The workers endpoint lists each configured model and its state. The chat models endpoint reports the serving engine's actual model and context window for Pi's readiness checks. Use `aimgr status` for the complete registry. The second pinned chat ID is `qwen3.8-27b-uncensored-mxfp4-public-snapshot-candidate`.

The gateway relays streamed chunks as they arrive and closes the upstream request when the client disconnects. It forwards Pi's tokenization, cache preview, compaction, priority, scheduling and telemetry routes. Worker administration is excluded. Whisper accepts audio through `/v1/transcription/raw`, `/v1/transcription/segments` and `/v1/transcription/batch`. The gateway caps bodies at 64 MiB.

Each single-image endpoint accepts a JPEG, PNG or WebP image up to 16 MiB and 16 megapixels. Coordinates refer to the image after EXIF rotation. The service accepts bytes only and loads the existing local weights offline.

POST JSON `{"texts":["first","second"]}` to MiniLM. Batches are limited to 128 nonempty strings, 262,144 characters per string and 2 MiB total. Input order is preserved. Paddle uses the existing weights in `images/ocr/models/paddleocr/PP-OCRv5_mobile_det` and MiniLM uses `text/models/all-MiniLM-L6-v2`. No automatic weight downloads are required.

| Endpoint | Output |
| --- | --- |
| `/v1/images/clip/embed` | Normalized 1,024-value image embedding and `preprocessing: siglip2-384-squash-v1` (Iris-compatible bicubic resize and normalization) |
| `/v1/images/ocr/recognize` | Text, polygon and confidence per line |
| `/v1/images/face/detect` | Detected face rectangles in x, y, width, height order and confidence |
| `/v1/images/face/detect?embeddings=1` | Same detections with a normalized 512-value embedding per face |
| `/v1/images/ocr/detect` | PP-OCRv5 text presence as boolean `text_detected` |
| `/v1/text/embed` | Normalized 384-value text vectors in `embeddings` |

## Source and configuration

The manager is independent of the Pi launcher. Its source lives in `~/Dev/aimgr/`. The deployer reads the engine checkout during packaging.

| File | Responsibility |
| --- | --- |
| `configs/profiles.json` | Chat identities, engine adapters, ports and release pins |
| `configs/models.json` | Legacy release settings, storage paths, auxiliary models, memory budgets, scheduling and retention |
| `registry.py` | Derive the runtime registry and export the compatibility settings for Pi |
| `llm_cache/` | Desktop cache CLI, inventory, dashboard and Pi session matching |
| `workers/host_control.py` | Serialize GPU access and worker operations, inspect services and containers, sample host resources and persist progress |
| `telemetry/pi_client.py` | Subscribe to manager events and update desktop Pi telemetry files |
| `workers/adapters.py` | Translate worker-specific health, activity, identity and progress into common status fields |
| `workers/chat_backend.py` | Check engine identities, drain requests, perform chat handoffs and recover from failed starts |
| `scheduler/resources.py`, `scheduler/scheduler.py` | Check hardware admission, queue background work and manage automatic workers |
| `workers/lifecycle.py`, `gateway/gateway.py` | Execute host operations and expose the HTTP and private control interfaces |
| `telemetry/maintenance.py`, `deploy.py` | Record operational events and install, verify and retire releases |

After changing chat release pins, run `python3 ~/Dev/aimgr/registry.py --sync-client` from the checkout to refresh the existing Pi launcher constants and profile mirror. The manager CI job checks contract equality, adapter behavior, scheduling, logging and retention without a GPU. The vLLM adapter still uses the shared Radiance controller for engine-specific snapshot and startup operations.

## Logs and retention

The gateway records operation names, worker names, device selection, elapsed time, return codes and timestamps under `~/.local/state/aimgr/logs/events.jsonl`. It keeps three rotated files of up to 4 MiB each plus the current file. Request bodies, model text and media are excluded. Worker diagnostics remain in the user journal. The manager owns the single GPU sampler and writes bounded hardware history under `~/.local/state/aimgr/gpu-hardware/`. Leave the former standalone sampler disabled while integrated sampling is active.

### Live telemetry

Use `ssh ai aimgr telemetry` or `GET /v1/manager/telemetry` through the existing local gateway on port 18000. The snapshot combines hardware, per-worker request counts and timings, available Qwen4 inference rates and cache counters. `last_first_byte_ms` measures the first HTTP body chunk. Pi calculates visible token and tool timings independently.

The desktop helpers share a monitor lock. The Pi launcher authenticates the shared tunnel and runs its own subscriber in `scripts/pi_aimgr_telemetry.py`. Older launchers use `aimgr/telemetry/pi_client.py`. That subscriber consumes `GET /v1/manager/telemetry/stream` and publishes the Pi sensor and Qwen3.8 scheduler files atomically. The stream sends newline-delimited JSON changes. Missing fields retain their prior value and null clears stale data. Hardware updates run at 4 Hz while subscribed. Full hardware history runs at 1 Hz even when no Pi window is open. The manager shares a single on-demand cache probe. Native chat-specific status still travels through the gateway. Other hosts without a managed tunnel retain the standalone helpers.

After a successful deployment the installer protects `current`, `previous`, the two newest releases, releases less than seven days old and directories containing a `.keep` file. It removes eligible manager releases and checks retained release references before removing associated Python worker code and environments. Cleanup of versioned Python worker releases waits for all Python worker units to be stopped. Model weights, snapshots, benchmarks and engine rollback data are outside this policy.

## Deployment and checks

The installer uses `~/.cache/uv` for manager releases and `/mnt/ai-nvme/.cache/uv` for Python worker releases. Each sync requests hardlinks and checks that the cache and environment share a filesystem. The settings apply only to that sync. A previously installed environment reused by lock hash keeps its existing files.

Engine source lives in `~/Dev/inference`. Both `~/tasks/coherence` and `~/tasks/vllm-coherence` remain compatibility links. See the [release layout](RELEASE_LAYOUT.md). The Git remote and Python distribution name are unchanged.

Use `ssh ai aimgr overview` to inspect the manager. The manager is installed on the AI host's main drive under `~/.local/share/aimgr/releases/`. The `current` and `previous` links select releases. `~/.config/aimgr/registry.json` points into the selected release. The deployer generates it from aimgr's model settings, chat profiles and verified release manifest. The user units live in `~/.config/systemd/user/`. The deployment expects the existing Qwen4 unit and installed model assets.

Worker code, runtimes, model weights and snapshots remain on the secondary drive under `/mnt/ai-nvme/`. Each image and text worker deploys its own copy of the [HTTP server](../runtime/python-workers/), one model module and its settings. CLIP, face and MiniLM keep separate `services/` and `runtime/` trees under `images/clip/`, `images/face/` and `text/`. OCR uses `images/ocr/{services,runtime}/{easyocr,paddleocr}/`. Each service pins an environment built from its model's dependency lock. The worker launcher resolves this pair once per start. From the aimgr checkout, use `python3 deploy.py --worker NAME` or `python3 deploy.py --rollback-worker NAME` while that worker is unloaded. The next request starts the selected pair. CPU units run with private devices. GPU units verify the R9700 PCI address. For faces the GPU worker converts the Buffalo L networks from ONNX in memory. CPU mode uses ONNX Runtime directly.

Use `deploy.py --prepare` to stage and verify without switching the gateway, or `deploy.py --keep-releases` to activate without pruning old releases.

```sh
cd ~/Dev/aimgr
UV_CACHE_DIR=/data/.cache/uv uv run --frozen python -m pytest -q
python3 deploy.py
systemd-analyze --user verify deployment/aimgr-tunnel.service
systemctl --user link "$PWD/deployment/aimgr-tunnel.service"
systemctl --user daemon-reload
systemctl --user enable --now aimgr-tunnel.service
cd ~/Dev/inference
scripts/pi-remote-qwen-radiance --no-install --preflight-only
scripts/pi-remote-qwen-radiance --no-install --no-backend-start -- --list-models
```

Deploy during a quiet gap. The installer verifies pins, checks units, refuses observed active gateway requests, and restarts only the manager on a release change. It attempts to restore the prior manager if startup fails. Recheck `ssh ai aimgr status` and the desktop models endpoint. Service diagnostics are in `journalctl --user -u aimgr` on the AI host and `journalctl --user -u aimgr-tunnel` on the desktop.

The normal Pi launcher shares the desktop SSH master and checks listener ownership. It keeps a per-session directory lease for agent files. An explicit port, a custom host, or an unavailable shared tunnel retains the dedicated transport path. Already running supervisors retain their original transport until relaunched.
