# aimgr

**aimgr is a self-hosted AI model manager that lets several applications
share one GPU.** It provides a single HTTP API for chat, transcription,
image analysis and text embeddings. Applications send their requests to
aimgr, which selects the model service, checks whether it can run and
forwards the results.

This setup runs aimgr on a Linux machine with an AMD Radeon AI PRO R9700.
The desktop connects over SSH and uses the `aimgr` command to control
the services and monitor GPU use.

For example, suppose you’re chatting with Qwen in Pi when Diarise queues
a recording for transcription. After 30 seconds of chat inactivity,
aimgr can park Qwen4 and start Whisper. Iris can still embed images on the GPU.
If you send another prompt, aimgr lets the current audio batch finish
and brings Qwen back before the next batch.
Diarise keeps track of which recordings are complete.

## How it works

```text
Desktop                              AI machine
Pi, Diarise, tgbackman, Iris
          │
   127.0.0.1:18000 ── SSH tunnel ──► aimgr.service (127.0.0.1:18000)
                                       ├── Qwen4 or Qwen3.8     Chat
                                       ├── Whisper              Transcription
                                       ├── SigLIP2              Image embeddings
                                       ├── PaddleOCR, EasyOCR   Text detection and recognition
                                       ├── Buffalo L            Face detection and embeddings
                                       └── MiniLM               Text embeddings
```

Each **worker** is a separate service that loads a model and runs inference.
For example, Radiance generates Qwen's responses. aimgr routes requests to
these workers, checks available GPU memory and queues work when the device
is busy. The image and text workers can also run on the CPU.

The **`aimgr` command** shows which workers are loaded, what is waiting and
how much GPU memory is in use. You can also use it to switch models, inspect
chat caches and see resource usage by application.

[Desktop commands](#desktop-commands) · [GPU sharing](#gpu-sharing-and-handover) · [Telemetry](#telemetry) · [Source layout](#source-layout) · [Deployment](#deployment)

## Desktop commands

With [aimgr deployed on the AI machine](#deployment) and the SSH host
`ai` configured, run these commands from the root of this repository.
Cache inspection uses the snapshot readers in aimgr and the Qwen3.8 modules in the sibling `qwen3.8-r9700` repository. Set `QWEN38_ROOT` for a different location.

```sh
mkdir -p ~/.local/bin
ln -s "$PWD/cli/desktop.py" ~/.local/bin/aimgr
aimgr
aimgr status qwen4
aimgr llm cache list
aimgr tunnel status
```

| Command | What it does |
| --- | --- |
| `aimgr` or `aimgr overview` | Display GPU use, worker names, queues and startup progress |
| `aimgr status`, `aimgr health` | Read all worker details as JSON, optionally for one worker |
| `aimgr doctor` | Verify SSH, tunnel, API, manager, service files, engine pins, worker installations and Pi profiles. An installed idle worker can be offline. |
| `aimgr watch [WORKER]` | Refresh the overview and jobs every two seconds. Use `--once` or `--interval SECONDS`. |
| `aimgr jobs`, `aimgr gpu` | Show active work, recent median-based time estimates, placement and memory budgets. |
| `aimgr models`, `aimgr releases`, `aimgr storage` | Inspect model locations, revisions, service and environment selections, and allocated bytes by directory. |
| `aimgr history [WORKER]` | Review retained activity, latency, throughput, loading times, failures and estimated GPU energy. |
| `aimgr logs [WORKER] --limit 20` | Show the latest content-free service and inference events. |
| `aimgr queue` | Show pending jobs, position within the current queue, time waiting and reason |
| `aimgr cancel JOB_ID` | Cancel a queued request before loading, batch commitment or inference |
| `aimgr scheduling` | Inspect admission limits, scheduling classes, measured costs and batching counters |
| `aimgr events` | Follow job and worker transitions. Press Ctrl+C to stop viewing |
| `aimgr capabilities` | List public routes by HTTP method |
| `aimgr benchmark` | Time manager health requests on AI after one warmup. Add `clip`, `paddle`, `face` or `ocr` for Iris synthetic batches of 1, 4 and 8. These start workers on demand. |
| `aimgr benchmark minilm` | Compare single queries and batches, including repeat lookups. |
| `aimgr benchmark qwen4`, `aimgr benchmark qwen38` | Send synthetic prompts to a ready, idle chat engine. Compare time to first token, prefix reuse and decode timings. The probe can displace warm cache entries. |
| `aimgr deploy [WORKER]`, `aimgr rollback [WORKER]` | Activate or restore a verified manager and Pi profile, or select one idle Python worker. |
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

### How commands reach the manager

Pi and the desktop CLI check `GET /v1/manager/health` for `worker_control: true`
before using the worker API. They verify that the shared SSH master owns
the desktop listener before sending a command. SSH authenticates the tunnel.
The HTTP API requires no token or pairing.

Both ends bind to `127.0.0.1:18000`. **Any process that can reach either
loopback endpoint can read detailed status and control workers.** Keep the
listener and the SSH forward on loopback. The manager rejects browser-origin
requests and still checks GPU availability and release compatibility.

When the tunnel is unavailable or the manager lacks the worker API, existing
commands keep using SSH. Alternate hosts and dedicated forwards also retain
their SSH path. The client never retries a submitted HTTP command over SSH.
If a switch is interrupted, check status before repeating it.

For recovery, `aimgr request` sends
JSON over SSH to the private socket at `$XDG_RUNTIME_DIR/aimgr/control.sock`
on the AI host. Local administration on that host also uses this socket.

The desktop-only `tunnel` command controls the local user service. Stopping or
restarting it interrupts clients sharing port 18000. The desktop-only `llm cache`
command uses engine adapters from `src/qwen_r9700_lab/` and local
Pi session metadata. Both `aimgr llm cache --help` and the vLLM help work
with aimgr alone. The alias `aimgr cache` accepts the same commands and options.
The Pi launchers delegate to this checkout. Set `AIMGR_ROOT`
when those launchers use a different directory layout.
`aimgr llm cache verify CHAT` explains disk compatibility and shows
current prompt reuse when Pi or the worker can confirm it.
`aimgr llm cache audit` checks the deployed stores independently of live
telemetry and reports findings with exit code 1. Run `aimgr llm cache --help` for
filters and `aimgr llm cache vllm --help` for Qwen3.8 maintenance operations.

## Application API

Desktop applications use `http://127.0.0.1:18000` through `aimgr-tunnel.service`.
Applications on the AI machine, including the diary archive controller, can
use that same address directly. aimgr selects the chat worker from the model
ID in the request and the other workers from the request path.

| Client | Request | What the application manages |
| --- | --- | --- |
| Pi | `POST /v1/chat/completions` | Conversation history, tool execution and the chat interface |
| Diarise | `POST /v1/transcription/segments` | Audio windows, overlap removal, resume checkpoints and SQLite |
| tgbackman | `POST /v1/transcription/segments` or `POST /v1/transcription/batch` | Grouping, content hashes, chunk offsets and sidecar transactions |
| Iris | Frame uploads, CLIP, face detection, OCR and text embeddings | Scanning, frame selection, rotations, search indexes and LanceDB |

`GET /v1/transcription/capabilities` returns the configured transcription
profile without loading a model. Use `GET /v1/manager/workers` for live
readiness. Install the matching transcription-server with its batch API before
submitting Telegram batches. The manager owns the Whisper service unit and
enforces its 24 GiB RAM limit and zero swap allowance.

### Batch transfers

When the transcription capabilities include `"audio_packet": "ASR1"`,
tgbackman can send the four bytes `ASR1`, a newline, one JSON header line
and the original audio files concatenated in header order. Each item gives
its SHA-256 and byte length. The server groups recordings by duration for
inference and preserves the mapping to each recording and its timestamps.
Older servers receive JSON with base64 audio.

Iris requests `X-Aimgr-Vectors: f32-v1` for CLIP batches and MiniLM. The
binary response contains a line with `F32V1`, a JSON metadata line with
matrix dimensions and the packed float32 values. Other clients can keep
using JSON. `aimgr history` records timing and cache statistics without
saving prompts, audio, frames or embeddings.

## GPU sharing and handover

Qwen3.8 has exclusive use of the GPU. Qwen4 and Whisper can each share
the R9700 with image and text workers. Their combined budgets exceed
the card's capacity, so aimgr switches between chat and transcription.
One transcription batch, one image batch and one text batch can run
concurrently. When Pi requests the GPU, admitted batches finish before
the handover. Qwen4 can resume alongside compatible automatic workers.
The host rechecks their systemd invocation IDs and driver allocations
under the device lock. If that check fails, the scheduler retries with
the automatic workers released. Manual reservations remain protected.

```mermaid
flowchart TB
  Pi & Diarise & tgbackman & Iris --> tunnel["Shared SSH tunnel on port 18000"]
  tunnel --> manager["aimgr gateway on the AI host"]
  manager --> chat["Chat / Qwen4 or exclusive Qwen3.8"]
  manager --> audio["Transcription / Whisper"]
  manager --> image["Images / CLIP, face, PaddleOCR or EasyOCR"]
  manager --> text["Text / MiniLM"]
  chat --> gpu["R9700 / memory and ownership checks"]
  audio --> gpu
  image --> gpu
  text --> gpu
  image --> cpu["CPU fallback"]
  text --> cpu
```

See the [mixed workload measurements and reproduction steps](benchmarks/results/20261219-mixed.md).


The `gpu.shared_budget_mib` settings in `configs/models.json` reserve
25 GiB for resident Qwen4 and 10 GiB for Whisper. The Whisper value is
a floor. The 16-clip speech run peaked at 9.0 GiB and raised its effective
budget to 10,363 MiB. The host checks memory at startup and before each
GPU batch, keeps a 3 GiB margin and reserves the unused part
of each loaded worker's budget. If the driver cannot attribute VRAM to
a worker, the guard reserves its full budget. Manual GPU workers must be
released before changing chat engines or parking a resident chat.

After 30 seconds without a chat request,
aimgr can borrow the GPU from an idle Qwen worker. It checks the service
invocation, the engine queue and the worker's admission controls before
releasing memory. A busy engine can refuse. Qwen3.8 flushes buffered
snapshot updates and shuts down. With at least 14 GiB of available host
memory, aimgr asks Qwen4 to park in place. The process can keep host
checkpoints and reload sealed weights from the model file. The driver must
show less than 2 GiB in use before Whisper can take the card. If the
engine retains too much VRAM, aimgr falls back to graceful shutdown.
Below 8 GiB of available host memory, aimgr can stop the exact parked
invocation and retain the intent to restart it. A full stop loses warm
state. Published disk checkpoints survive either path.

Pi calls `POST /v1/chat/resume?model=MODEL_ID` with no body before checking
readiness. A prompt waits for active GPU batches to finish and takes
priority over queued work. A two-second grace period covers Pi's readiness
checks before submission. Only the chat temporarily displaced by aimgr is
automatically restarted. Manually stopped models stay stopped. Health and
telemetry checks never trigger a restore. Without a new prompt, aimgr returns
the GPU when its automatic Whisper worker expires after 60 idle seconds.
Repeated use can extend retention up to 300 seconds. With a chat waiting
to return and enough samples, the scheduler shortens this timeout using
the recent gaps between windows and median restore time. If Whisper needs recycling
between windows, a 20-second grace period lets the next window arrive
without an extra chat reload. Interactive requests bypass this delay.
The name of the displaced worker survives a manager restart in
`$XDG_RUNTIME_DIR/aimgr-return-worker`.

A background request yields between audio windows or image batches. The
gateway retains queued input in bounded RAM and checks placement again after
a handover. CPU work can continue. A 120-second wait can return HTTP 503.
The application owns durable checkpoints and retries unfinished work.
The manager never replays completed requests or stores their input on disk.
`chat_yields` counts waits for chat availability per background worker.

The manager uses AMD KFD memory samples to raise the admission budget for
Whisper, image and text workers to their measured peak plus 12.5% when
that exceeds the configured minimum. Resident chat uses its measured peak
or configured floor, whichever is higher. The worker's own allocator
limit is unchanged. When known, the scheduler chooses a peak by build, batch size,
input side and precision. A new shape uses the conservative model peak.
The host guard reads `$XDG_RUNTIME_DIR/aimgr-worker-peaks.json`. Matching
worker revisions recover peak and shape estimates across reboots from
`~/.local/state/aimgr/residency.json`. At dispatch, the scheduler budgets
the full measured peak. Below 1 GiB of extra room it caps image batches at
two frames, and below 512 MiB at one frame. An unsafe projection or missing
device counters defer the request. Use `aimgr status clip`
to compare `measured_peak_bytes`, `effective_budget_mib` and live placement.

Iris bulk CLIP requests can hint that face detection is next. The scheduler
can start that worker under normal GPU admission checks. Workers serving a
single request expire earlier. Frequently used workers can stay warm longer.
Only idle, automatically started Python workers with the same systemd invocation
can be recycled after three consecutive failed probes. Repeated failures pause
automatic starts for up to five minutes. The next request retries startup.

### Queue order and model placement

Chat retains its separate GPU handover guard. Its engine schedules individual
answers. Each background worker has its own queue. Image workers share
one GPU slot. Text and transcription each have an independent slot.
The gateway accepts these optional headers.

| Header | Effect |
| --- | --- |
| `X-Aimgr-Profile` | `interactive`, `user`, `background` or `maintenance`, in that order. `bulk` means `background`. Transcription batches default to background and other non-chat requests to user. |
| `X-Aimgr-Deadline-Ms` | Positive integer limiting the admission wait within the configured timeout. An accepted inference can run longer. |
| `X-Aimgr-Request-Id` | Optional correlation label of 1–64 ASCII letters, digits, underscores, periods or hyphens. Use an opaque value. Anyone on the trusted endpoint can read active jobs. |
| `X-Aimgr-Reservation` | Present a short-lived token for the matching worker to move up one class, up to interactive. |

Within a class, the scheduler favours a different client from the last one,
then the earlier deadline. After two seconds in one queue, older requests
take precedence in arrival order. This does not override GPU safety, chat
handover or a draining worker. A reservation accepts a JSON body such as
`{"worker":"clip","seconds":10}`. The maximum is 30 seconds per reservation,
with one live reservation per worker. The token can delay idle release or
automatic borrowing. It neither starts a model nor guarantees exclusive use.

For eligible cold starts, aimgr compares median startup and per-item costs
after observing at least three requests and one load on each device. Small
MiniLM queries can use CPU immediately. Recent chat restore costs can extend
the idle delay before bulk work borrows the GPU. Frequent image sequences
can trigger speculative startup after five observations with at least 80%
agreement. The scheduler keeps bounded timing samples, batch limits and
worker transition counts in `~/.local/state/aimgr/residency.json`. It discards
estimates for changed worker identities. Reservations expire on restart.
The file contains no prompts, audio, images or client identifiers.

A CPU worker needs recent bulk demand and sufficient free VRAM to merit
promotion. After a refusal, a change in capacity or a worker release can
enable another attempt. Idle CPU workers can stay warm for eight minutes
(15 for MiniLM) with at least 12 GiB of host memory available. Under 6 GiB,
the idle limit falls to 15 seconds. For a queued background batch, aimgr
can release idle automatic GPU workers if the estimated savings cover
their shutdown and likely reload costs. Hardware guards still apply.

`aimgr scheduling --json` exposes startup phases, file read-ahead hints,
recent lifecycle durations and promotion decisions. Qwen3.8 reuses TVM FFI
and AMD COMGR artefacts under `llm/qwen/cache/qwen3.8/runtime/aimgr-*`
on the AI drive. Each directory is keyed by engine image, runtime ABI and
pinned files. Read-ahead is advisory. The native Qwen4 loader uses direct
I/O and skips that step. See the [R9700 measurements](benchmarks/results/20261218-residency.md).

Compatible background and maintenance requests can share a worker invocation
for MiniLM, image batches and Whisper ASR1. The collection window is up to
2 ms under recent demand or contention. The gateway checks options and
limits, restores image indices and separates results by input or audio digest.
Region-specific requests, explicit deadlines, reservations and authenticated
requests stay separate. A combined batch shares a failure outcome. Its members
cannot be individually cancelled once assembled. Use `GET /v1/manager/jobs`
to check `cancellable` and obtain the server-generated ID. Queue order is
local to the resource each request is waiting for.

See [the scheduler benchmark](benchmarks/results/20261218-manager.md) for
the measured costs and limitations.

## Resource accounting

`aimgr usage` groups requests by application and worker. `aimgr usage whisper`
limits the report to transcription. The same data appears in `aimgr metrics`
and the telemetry snapshot. These live counters reset on restart.

`aimgr history` reads `~/.local/state/aimgr/statistics.sqlite` on AI. The
gateway writes bounded labels and numerical observations in batches. The
default retention is 30 days (`retention.history_days`) and up to 100,000
request observations. Daily usage totals survive the request cap. Timings
are in milliseconds. While Qwen4 handles requests, aimgr samples its nonzero prefill and decode rates at two-second intervals. Short calls can fall between samples. Worker GPU watt-hours divide sampled socket power across
simultaneous GPU requests by active time. They exclude periods without recent
sensor readings and cannot separate unrelated GPU activity. Input content,
paths, prompts, audio, images, lease keys and chat identifiers are excluded.

- `gpu_slot_seconds` measures time spent serving GPU requests, split equally
  among overlapping requests. Queue waits and cold background startup are excluded.
- `estimated_gpu_busy_seconds` weights those intervals by sampled GPU utilisation.
  `sampled_seconds` shows coverage. Short requests and unrelated GPU activity
  can skew the estimate.
- `peak_worker_vram_bytes` records the highest observed resident worker memory
  during a request, including the shared model. It can be absent if no fresh
  sample was available. Do not add shared peaks across applications.
- `cpu_request_seconds` measures elapsed time for CPU workers.

## HTTP API

Use `http://127.0.0.1:18000` on the AI host or through the desktop SSH tunnel.
The [route table](gateway/api_routes.py) also accepts older client URLs and
maps them to the same handlers without redirecting or resending uploads.
Chat operations depend on the selected engine. The CLI uses the worker routes below.

Use `GET /v1/manager/health` to check the gateway even when no model is loaded.
`GET /v1/manager/workers` returns a `workers` object keyed by worker name, with
the configured model ID, kind, device and current state. An offline worker can
show its configured device policy, such as `auto`. A failed probe returns
`unreachable` for that worker. Neither request starts a model.

For the serving LLM, use `GET /v1/chat/health` and `GET /v1/chat/models`.
OpenAI clients can continue to use `/v1/models`, `/v1/chat/completions` and
`/v1/completions`. The older `/health` and `/v1/health` still check the chat engine.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/v1/manager/health` | Check aimgr and its uptime |
| GET | `/v1/manager/capabilities` | Discover available routes, profiles and event format |
| GET | `/v1/manager/openapi.json` | Download the live OpenAPI 3.1 description |
| GET | `/v1/manager/models` | List configured models, worker mappings and placement options |
| GET | `/v1/manager/models/{model}` | Inspect one model by ID or worker name. Use the worker name for IDs containing slashes |
| GET | `/v1/manager/jobs` | List live requests, including inference |
| GET | `/v1/manager/jobs/{job}` | Check phase, placement and cancellation eligibility |
| POST | `/v1/manager/jobs/{job}/cancel` | Request cancellation before commitment. An active job returns 409 |
| GET | `/v1/manager/events` | Follow live job and systemd events as newline-delimited JSON |
| GET | `/v1/manager/scheduling/policy` | Inspect limits, cost estimates and combined request counts |
| GET | `/v1/manager/scheduling/queue` | Inspect waiting jobs and workers |
| GET, POST | `/v1/manager/scheduling/reservations` | List active holds without tokens or request a short hold |
| POST | `/v1/manager/scheduling/reservations/{token}/release` | Release a hold early |
| GET | `/v1/manager/telemetry/history` | Get aggregate timings, outcomes and resource usage |
| GET | `/v1/manager/scheduling` | Inspect workload queues, GPU handover and admission policy |
| GET | `/v1/manager/workers` | List models and check each worker’s state |
| GET | `/v1/manager/workers/{worker}` | Inspect one worker without probing the others |
| POST | `/v1/manager/workers/{worker}/load` | Start the worker subject to GPU admission |
| POST | `/v1/manager/workers/{worker}/unload` | Stop an idle worker |
| POST | `/v1/manager/workers/{worker}/drain` | Block new work while existing requests finish |
| POST | `/v1/manager/workers/{worker}/resume` | Reopen admission |
| GET | `/v1/manager/telemetry` | Read hardware and worker counters. Add `?detail=workers` for lifecycle state |
| GET | `/v1/manager/telemetry/stream` | Subscribe to telemetry updates |
| GET | `/v1/chat/health` | Check the serving chat engine |
| GET | `/v1/chat/models` | Read the serving model and context window |
| GET | `/v1/chat/stats` | Read chat engine statistics |
| GET | `/v1/chat/sessions` | Inspect engine sessions |
| GET, POST | `/v1/chat/scheduling?model=<id>` | Discover scheduling features or update a single chat’s answer lease |
| POST | `/v1/chat/resume` | Request the return of a displaced chat engine |
| POST | `/v1/chat/completions` | Generate a chat response |
| POST | `/v1/chat/text-completions` | Complete a text prompt |
| GET | `/v1/chat/cache/snapshots?model=ID` | Read anonymised snapshot metadata for Qwen4 or Qwen3.8 |
| GET | `/v1/chat/cache/statistics?model=ID` | Get aggregate state and storage counters |
| POST | `/v1/chat/cache/flush?model=ID` | Publish pending Qwen3.8 data. Qwen4 publishes automatically and returns 409 |
| POST | `/v1/chat/cache/preview` | Estimate prompt reuse |
| POST | `/v1/chat/cache/check-reuse` | Check cached context against a prompt |
| POST | `/v1/chat/cache/prefetch-snapshot` | Prefetch a saved snapshot |
| POST | `/v1/chat/warm-tool-grammar` | Prepare the tool grammar |
| POST | `/v1/chat/tokenize` | Tokenize input |
| POST | `/v1/chat/prepare-compaction` | Prepare a compaction request |
| GET | `/v1/transcription/capabilities` | Discover Whisper support without starting it |
| POST | `/v1/transcription/raw` | Transcribe audio |
| POST | `/v1/transcription/segments` | Return timestamped segments |
| POST | `/v1/transcription/batch` | Transcribe multiple recordings |
| GET | `/v1/images/capabilities` | Discover the frame protocol and model revision |
| POST | `/v1/images/upload` | Upload images once for several workers |
| POST | `/v1/images/release` | Release a frame lease |
| POST | `/v1/images/clip/embed` | Embed an image with SigLIP2 |
| POST | `/v1/images/clip/embed/batch` | Embed selected frames |
| POST | `/v1/images/face/detect` | Find faces with Buffalo L. Add `?embeddings=1` for vectors |
| POST | `/v1/images/face/detect/batch` | Process faces in selected frames |
| POST | `/v1/images/ocr/detect` | Detect text with PaddleOCR |
| POST | `/v1/images/ocr/detect/batch` | Detect text in selected frames |
| POST | `/v1/images/ocr/recognize` | Read text with EasyOCR |
| POST | `/v1/images/ocr/recognize/batch` | Read text in selected frames |
| GET | `/v1/text/capabilities` | Discover text models, formats and limits |
| POST | `/v1/text/embed` | Embed a list of strings with MiniLM |

### Scheduling

Use `GET /v1/chat/scheduling?model=<id>` to discover the supported priorities, request
ownership and tool grace period. A capability response describes the protocol. Check
`/v1/chat/health` for worker readiness. POST to the same scheduling URL with the six
fields `chat_id`, `client`, `answer`, `sequence`, `priority` and `active`. Increase the
sequence number on each update. Send `active: false` when the answer finishes.
HTTP 409 indicates that another window owns the answer. Scheduling traffic bypasses
the inference queue and does not keep the GPU busy.

aimgr supplies Qwen3.8's snapshot ABI and translates its errors. Qwen4 supports the
lease format directly. Older Qwen3.8 clients can still POST their own ABI through
`/v1/chat/priority` or `/qwen-radiance/priority`.

Use `GET /v1/manager/scheduling` for the shared GPU. Its read-only
`urn:aimgr:scheduling:v1` response includes handover state, each worker's active and
queued gateway requests, waits and transitions, and the configured queue limits.
These counts exclude queues internal to an engine. Reading the snapshot never starts
a worker or changes its priority.

### Worker administration

Worker POST routes accept an empty body or a JSON object of up to 4096 bytes.
Load accepts `if_free`
for chat or `device` for Python workers. Pi also supplies release hashes in
`pinned` mode or the legacy contract hash in `legacy` mode. A plain GET
returns filtered fields. Detailed GET views include `?view=current`
on the collection, `?view=control` on one worker and `?view=legacy&contract=…`
on Qwen3.8. Control responses carry the manager exit `code` and optional
`report` and `error`. HTTP 409 preserves busy codes 75 and 76.

### Sharing images between workers

1. Check `GET /v1/images/capabilities`. This leaves the workers unloaded.
2. Send a JSON array of byte lengths, a newline and the concatenated images to
   `POST /v1/images/upload`. Check the returned packet SHA-256.
3. Send JSON with the opaque lease, unique zero-based indices and batch size
   to the relevant image batch endpoints. Match results by index.
4. In a `finally` block, call `POST /v1/images/release` with the lease in
   the `X-Frame-Lease` header.

Leases expire after five idle minutes. Upload again after HTTP 410.
The RAM cache holds up to 128 MiB and 64 leases including uploads.
Keep lease tokens private. Use `X-Aimgr-Profile: bulk` for background batches.
Telemetry reports frame counts separately from requests in `last_frames`,
alongside `last_inference_ms`, `last_oom_reductions` and `frame_cache`.

## Telemetry

Run `aimgr telemetry` on the AI host for all workers or `aimgr telemetry qwen4` for one. Clients on the trusted host or desktop tunnel can use the same manager on loopback port 18000.

| Request | Result |
| --- | --- |
| `GET /v1/manager/telemetry` | Current hardware, history status, gateway counters per worker, pending transitions, available Qwen4 performance counters and Qwen3.8 cache coverage count |
| `GET /v1/manager/telemetry?detail=workers` | On-demand snapshot with device and lifecycle state per worker. Legacy standalone diary processes are reported only while holding the ROCm device. |
| `GET /v1/manager/telemetry/stream` | Newline-delimited JSON with schema `urn:aimgr:telemetry:v1`. Apply each present hardware or cache field, retain omitted fields and expire fields set to null. |

The `workers` entries for audio, image and text inference include `waiting_for` and per-client
`queued`, `active` and `requests` counters. The advisory `X-Aimgr-Client` label
accepts `diarise`, `tgbackman` and `iris`. Other values count as `other`.
Chat requests carrying Pi request or cache identifiers are attributed to
`pi`. Labels help rotate callers of equal priority. They confer no authority.

Use `uv run python api/export.py` for a local OpenAPI document or add
`--client pi`, `--client iris`, `--client diarise` or `--client tgbackman`
for the minimum route set verified by deployment. Gateway errors include
`error.message`, `error.status` and `error.retryable`. Worker responses retain
their original formats. Check job state before retrying a mutation.

Public status reads share probes for up to 250 ms. Systemd notifications
invalidate cached state and wake the scheduler. The manager can fall back
to systemctl. Lifecycle decisions use fresh identity checks. Snapshot reads
share an inventory scan for three seconds. Snapshot IDs are hashed. Qwen4
reports allocated bytes and Qwen3.8 reports file bytes. A compatible store
alone cannot establish whether the next prompt has a matching prefix.

The event stream opens with `connected` and sends keepalives during quiet
periods. Refresh job and worker state after a reconnect or a `resync` event.
History separates preparation, admission wait, load and `inference_ms` (time
forwarding and receiving the worker response, including streaming). Older
records lack preparation time.

The stream shares one GPU reader across subscribers. It samples temperatures, fan and VRAM at 4 Hz while subscribed and 1 Hz when idle. Full diagnostic readings are recorded once per second in two rotating 32 MiB files under `~/.local/state/aimgr/gpu-hardware/`. Only the manager should own the history lock. The writer holds an exclusive lock to prevent multiple samplers from appending to the same history.

The cache probe runs on demand for subscribers. The stream can include chat identifiers for cache attribution. Keep it on the trusted side of any guest relay. The summary excludes per-chat data. Neither endpoint records prompts, answers or media. Worker request counters cover forwarded POSTs and reset with the manager. First byte measures the first HTTP body chunk. Pi calculates token and tool timing locally. Native session-specific reads still use the gateway's worker routes.

The manager owns the hardware sampler and its tests. The cache probe lives in `src/qwen_r9700_lab/`. Deployment copies both into the hashed release. Stable protocol identifiers in historical GPU records and client profiles are preserved for compatibility.

## Source layout

```text
~/Dev/
├── aimgr/
│   ├── configs/       models.json and profiles.json
│   ├── api/           routes, compatibility checks and client contracts
│   ├── cli/           desktop and host commands, displays and watch loop
│   ├── diagnostics/   installation, model and service checks
│   ├── gateway/       HTTP forwarding and RAM-only frame leases
│   ├── storage/llm_cache/  cache CLI, session metadata and indexes
│   ├── workers/       adapters, chat handover, host locks and service lifecycle
│   ├── scheduler/     queue, GPU admission and memory limits
│   ├── telemetry/     hardware, cache, inference, request counters, events and retention
│   ├── deployment/    release coordination, rollback and systemd templates
│   ├── tests/         CPU-only integration and policy checks
│   ├── registry.py    compile the model registry and export client pins
│   └── deploy.py      package, check and install an allowlisted release
├── qwen3.8-r9700/    Qwen3.8 engine, block snapshots and KFD diagnostics
├── qwen4-r9700/      Native engine, chat snapshots and GPU build checks
├── image-inference/  SigLIP, Buffalo, PaddleOCR and EasyOCR
└── text-inference/   MiniLM text embeddings
```

Pi can live alongside these checkouts or in `~/repos/pi-client`. Its launcher code is in `launchers/radiance/`. Whisper remains in `transcription-server`.

Pi installs independently. Its standalone worker client uses the same v1 routes as the desktop CLI. HTTP and the recovery socket share admission checks and the `urn:aimgr:control:v1` schema. Older clients may omit the schema. Unknown versions are rejected before dispatch.

Use `python3 registry.py --sync-client` to export qualified release pins to a Pi checkout. Run `python3 tools/link_workspace.py` only for integration tests and engine development. The manager's source deployer reads each worker from its own repository. You can override the default sibling directories with `IMAGE_INFERENCE_ROOT`, `TEXT_INFERENCE_ROOT`, `QWEN38_ROOT`, `QWEN4_ROOT` and `COHERENCE_PI_CLIENT_ROOT`.

For the historical integration suite only, use `python3 tools/link_workspace.py --legacy`. This creates the combined `inference/` view. Existing lab installations retain that view. See [verification](verification/README.md).

### How a request reaches a worker

`configs/model-catalog.json` defines model weights and memory budgets for
the Python workers. `configs/models.json` defines worker policy and
`configs/profiles.json` identifies chat engines. `registry.py` validates
and compiles these inputs during deployment.
`gateway/gateway.py` accepts application requests. `scheduler/scheduler.py`
queues background work and `scheduler/resources.py` checks device capacity.
`workers/adapters.py` interprets worker status, `workers/lifecycle.py`
controls systemd units and `workers/chat_backend.py` coordinates chat model
switches. `telemetry/maintenance.py` records events and manages release retention.

### Component ownership

The manager owns snapshot inspection, compatibility checks, maintenance, release selection, rollback and GPU telemetry. The modules are in `storage/llm_cache/`, `llm/shared/`, `src/qwen_r9700_lab/` and `telemetry/`. Each Qwen engine owns its snapshot writer and restore path, native kernels and diagnostic captures. The Qwen4 build driver validates the patch series and compiled artifacts before aimgr verifies and selects the runtime and service pair.

Each image and text worker has its own process, idle timer, service release,
Python environment and dependency lock. The source for the HTTP server lives
in `runtime/python-workers/`. Each deployment copies it alongside one model
implementation and one set of settings. Paths below are relative to
`/mnt/ai-nvme/` on the AI host.

| Worker ID | Source checkout and directory | Service directory | Environment directory |
| --- | --- | --- | --- |
| `clip` | `image-inference/clip/` | `images/clip/services/` | `images/clip/runtime/` |
| `face` | `image-inference/face/` | `images/face/services/` | `images/face/runtime/` |
| `paddle` | `image-inference/ocr/paddleocr/` | `images/ocr/services/paddleocr/` | `images/ocr/runtime/paddleocr/` |
| `ocr` | `image-inference/ocr/easyocr/` | `images/ocr/services/easyocr/` | `images/ocr/runtime/easyocr/` |
| `minilm` | `text-inference/minilm/` | `text/services/` | `text/runtime/` |

Before rolling back to a release that uses the old top-level image paths,
stop the image workers and restore the earlier directory layout on the AI
drive. The release's `registry.json` lists the required model paths.

The worker manifest `runtime/python-workers/sources.json` maps each worker to its module. The deployer hashes the model's `pyproject.toml` and `uv.lock` to identify its environment. That hash is part of the service release alongside the module, server and settings. On startup, systemd runs `worker_layout.py`, which resolves the service's pinned environment and replaces itself with the worker. uv can hardlink identical package files from the AI drive's cache across environments.

The release includes the manager host code and the engine adapters it needs. The vLLM probe runs from `engines/radiance_cache_residency.py` inside that release. The desktop CLI, session indexes and Pi subscriber stay on the desktop. Existing GPU lock names and operation records are shared with earlier releases.

## Deployment

On the AI machine, `aimgr.service` reads `~/.config/aimgr/registry.json`
and stores runtime history under `~/.local/state/aimgr/`. The desktop runs
the SSH tunnel and the CLI.

Run `aimgr deploy --prepare` to verify a candidate on AI. Run `aimgr deploy`
in an idle gap to switch the manager, its packaged inference components and
Pi settings. The qualified Qwen binaries must already be installed. This
operation keeps the live chat engine running and refuses a mismatched native
unit or binary. It checks the desktop profile and API after activation.
A failed verification restores the prior selection. `aimgr rollback` uses
the previous local receipt and requires a compatible native release.

1. For a changed release, update the profiles and pinned inputs under `configs/`. Run `python3 registry.py --sync-client` after changing chat pins. This updates the Pi lifecycle profile and the launcher pins.
2. `deploy.py` consumes the registry, worker files, locked dependencies and unit templates. It produces a hashed archive, verifies its contents on the host, prepares the environments and checks unit definitions. Activation requires a quiet gateway. It restarts only the manager and keeps the previous release.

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

Use a normal `python3 deploy.py` deployment to run retention after activation. Installed manager releases live under `~/.local/share/aimgr/releases/` on the AI system drive. The manager records its packaged worker versions in `worker-releases.json`. Each worker keeps its own `current` and `previous` links under its service and runtime directories. Model weights remain under each workload's `models/` directory.

### Deploy or roll back one worker

From the aimgr checkout, run `python3 deploy.py --worker clip` to update just CLIP. Substitute any worker ID from the table. After a second release, `python3 deploy.py --rollback-worker clip` selects the previous service and its pinned environment. The worker must be unloaded and have no active or queued requests. The next request starts the selected release. Other workers and the gateway keep running.

Use a full deployment for registry or unit changes. A full deployment selects the worker versions built from the current model checkouts. Retention protects selected releases, previous releases and the environments required by retained services.

For a manager rollback, use the saved previous release directory on the AI host and run its own `python3 deploy.py install --keep-releases` when the gateway is idle. Verify hardware and engine paths before crossing a storage migration. The engine checkout documents the Qwen release layout and data ABI in `docs/RELEASE_LAYOUT.md`.

### Desktop tunnel

From the aimgr checkout on the desktop, link and start the user service.
It forwards the HTTP endpoint and provides a private SSH control socket.

```sh
systemctl --user link "$PWD/deployment/aimgr-tunnel.service"
systemctl --user daemon-reload
systemctl --user enable --now aimgr-tunnel.service
```

## Verification

Run `uv run --frozen python -m pytest -q --standalone` to exercise the real gateway, GPU policy, scheduler and telemetry using simulated engine lifecycle data. With the sibling repositories and the compatibility view available, omit `--standalone` to verify the actual release inputs.
