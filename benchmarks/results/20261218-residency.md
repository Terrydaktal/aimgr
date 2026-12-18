# R9700 model handovers on 18 December 2026

These are individual observations on the shared 32 GiB R9700 during idle
periods. They measure different boundaries. No request bodies are saved here.

| Operation | Observed time | Boundary |
| --- | ---: | --- |
| First Qwen4 to Qwen3.8 switch | 115.41 s | Manager control command through API readiness |
| Repeat with persistent compiler caches and file read-ahead | 95.68 s | Same control command |
| Qwen3.8 to Qwen4 switch | 25.82 s | Includes outgoing shutdown, reported Qwen4 startup was 17 s |
| Patched Qwen4 park | 0.405 s | Administrative request through driver VRAM below 2 GiB |
| Patched Qwen4 restore | 7.863 s | Native load from parked state |
| Transcription with idle Qwen4 | 5.66 s | One second of synthetic silence sent to the segments endpoint |
| Pi resume after transcription | 8.33 s | HTTP request through Whisper stop and Qwen4 readiness |

## Qwen3.8

Run `benchmarks/bin/qualify_model_switch.py --switch-and-restore` on the AI
host in a quiet window. It checks current work and reservations before
switching. This stops both chat workers in turn and clears their warm state.

The first switch back exposed a packaging problem in the manager's snapshot
helper. After restoring the service and correcting the package layout, the
repeat completed without intervention. Both compiler cache paths were
verified in the running container. File read-ahead issued hints for 20,497
MiB in 218 ms. The worker logged engine initialisation at 50.04 s, model
loading at 16.10 s duration including 12.57 s of weight reads, and API
startup completion at 88.33 s from its first log line. These durations
overlap. The two runs cannot isolate compiler caching from file caching or
other variation. The 19.73 s difference is a measurement of this pair.

## Qwen4 and Whisper

In the original engine an explicit park made 24.76 GiB available to the
fleet allocator. The driver still charged the process for the pages, and
the guard refused to start Whisper. The patched engine trims spare pages
on administrative parking. The driver then reported 489,205,760 bytes in
use. Built-in KV flexibility reported zero reclaimable bytes in a separate
short test, so production keeps the existing KV configuration.

The previous 2.10.1 executable wrote a synthetic text and a synthetic tool
continuation to an isolated tier. Engine `radiance-2.10.1-f6ff5241ecff35e5`
read 2,048 tokens from disk in each case. After a park and restore, each
continuation reused 4,096 tokens. All generated IDs matched the predecessor.
The production service retains its existing snapshot directory and checks
the previous reference executable. The reserve and ownership checks in
aimgr still apply.

A separate live test used `POST /v1/transcription/segments` and then
`POST /v1/chat/resume`. The service invocation remained unchanged. The
fleet recorded one load, one park and one restore. Whisper released the
device before Qwen4 resumed. Parking retains host state and can reread
sealed pages from the model file. It does not promise every chat a warm hit.
