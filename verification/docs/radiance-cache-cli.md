# Inspect the Qwen KV caches

Run `aimgr llm cache` on the desktop to see both chat workers. The dashboard reads
aimgr through the existing SSH tunnel on port 18000. It uses SSH to inspect
storage on `ai` even when the workers are unloaded. Opening the dashboard
leaves the GPU and checkpoints alone. The compatibility alias `aimgr cache`
accepts all the same subcommands and options.

Install the desktop client by linking the aimgr checkout's `gateway/desktop.py`
to `~/.local/bin/aimgr`. The CLI, dashboard, desktop indexes and guest metadata
reader live in `aimgr/llm_cache/`. They load the engine adapters from the adjacent
inference checkout or `INFERENCE_ROOT`. The snapshot readers, maintenance
operations and engine audits remain in `inference/src/qwen_r9700_lab/`.

The older `kv-cache` and `qwen-radiance-cache` commands delegate to the same
aimgr modules. They find aimgr next to inference by default. Set `AIMGR_ROOT`
to the manager checkout if you keep them in different directories.

| Command | Result |
|---|---|
| `aimgr llm cache` | Live dashboard in a terminal, one snapshot when piped |
| `aimgr llm cache --model qwen4 list` | Native store and worker records |
| `aimgr llm cache --model qwen3.8 list` | vLLM snapshot manifests |
| `aimgr llm cache show CHAT` | Details for a chat hash prefix or project substring |
| `aimgr llm cache verify CHAT` | Explain disk status and show confirmed prompt reuse when available |
| `aimgr llm cache watch --json --interval 5 --count 3` | Three JSON records, five seconds between refreshes |
| `aimgr llm cache audit` | Check both stores and report any findings |
| `aimgr llm cache clean` | Preview test caches and orphaned labels, including lock status |
| `aimgr llm cache clean --apply` | Remove eligible files and report any blocked stores |
| `aimgr llm cache clear --model all` | Preview clearing both disk caches. Select `qwen4` or `qwen3.8` to limit the operation. |
| `aimgr llm cache delete CHAT_ID --model qwen4` | Preview deleting a single chat snapshot. Also accepts `qwen3.8` |
| `aimgr llm cache gc --model qwen4` | Preview reclaiming objects outside all published manifests |
| `aimgr llm cache dedupe --model qwen3.8` | Compare compressed blocks and preview savings from hardlinks |
| `aimgr llm cache vllm audit` | Detailed Qwen3.8 diagnostics |
| `aimgr llm cache vllm --help` | All Qwen3.8 options, including maintenance operations |

Scroll with the arrow keys or Page Up and Page Down. **Home** and **End**
jump to the first and last columns. The chat name stays visible when scrolling
across the table. Press **i** for details,
**r** to refresh storage and **q** to quit. Live queries run every five seconds
by default. The slower storage inventory runs every 30 seconds. JSON includes
separate observation times for both. Offline means aimgr reported that state.
Unknown means the dashboard could not confirm it.

## Reading the table

Chats from both models appear together in alphabetical order by displayed name.
The table uses `qwen3.8-27b` and `qwen4-35b-a3b`. Press **i** to see chat IDs
and the reason for each disk status. JSON retains the full model ID, project,
process and ABI metadata.
A chat can appear under both models if it has used both. The local reader extracts
titles, model changes, compaction boundaries and token counters from session
files. It caches summaries of unchanged files locally. The dashboard sends no transcript
to the AI machine.

On the desktop, `aimgr llm cache list --chat opsec` filters the table to matching
names, including `[opsec] /workspace/project`. Default session discovery checks
the running Opsec VM through its existing serial SSH connection. It never boots
the VM. The guest reads Pi history inside the workspace and returns workspace
paths, hashed identities, model usage and turn counters. Messages, custom
titles and raw session IDs stay in the VM. The desktop applies the relay's
namespace before matching snapshots and live requests. A chat can appear with
`No snapshot` and a last-turn context count even when the current prompt's disk
coverage is unknown. JSON identifies these rows with `"origin": "opsec"`.

Use `--no-sessions` to skip desktop and VM discovery. An explicit
`--sessions-root` restricts discovery to the supplied local roots. Storage
audits and `--host local` do not query the VM.

Activity describes the current request for each chat. It shows Queued,
Preparing, Restoring, Prefilling, Generating or Paused while a request is
active. Idle means the chat has no active request, including when its worker
is offline. Unknown means the reader cannot confirm activity. Disk status
describes saved checkpoints independently. Press **i** for cache coverage
and pending updates.

GPU tok and RAM tok show resident token counts when available. Context tok
uses the current prompt, worker session or last recorded Pi turn for the
matching model and generation.

**Disk tok** is the prefix the worker can match on disk alone for the projected
prompt. **Cold tok** is the remainder of that existing context. For example, a
55,275-token context with a 53,248-token disk match needs 2,027 tokens of
prefill after a disk-only restore. A RAM hit can make actual prefill shorter.
The preview excludes Pi's synthetic next message when context length is known.
A dash means the measurement is unavailable. Press **i** to see the physical
snapshot count and the live request's separate prefill progress.

The table uses the JSON fields `reuse_status`, `reuse_reason`,
`disk_matched_tokens` and `disk_cold_tokens`. Existing JSON consumers can
still use `disk_status` and `disk_reason` for physical storage inspection,
`disk_tokens` for durable coverage from the best available source and
`cold_tokens` for live prefill remaining. `saved_tokens` records the last
published or labelled checkpoint independently of the current match.

**Disk bytes** reports storage independently of token reuse. An invalidated
snapshot can still occupy space. `0 B` indicates no attributable storage,
and `-` indicates that the measurement is unavailable. Qwen3.8 uses the
snapshot file lengths.
Press **i** or run `aimgr llm cache show CHAT` for additional counters.
For Qwen3.8, Published / last turn compares the stored manifest with local
usage. Blocks shows valid versus expected blocks. Handover RAM and Tail RAM show
parked data and buffered snapshot updates while the worker reports them.

**Reads** and **Writes** count cumulative snapshot bytes transferred since
tracking began. The model totals include recorded transfers for deleted
chats. Compaction and cache clears preserve those totals. JSON rows expose
`read_bytes` and `written_bytes`. The older `traffic_bytes` field remains
an alias for writes.

Qwen4 counts stored payload sizes after compression or raw fallback. A new
object is charged once to its first writer. Each successful read counts
against the requesting chat, including prefetches. SQLite metadata, the
write-ahead log and storage overhead are excluded. Tracking began on
17 December 2026. Existing snapshots can therefore show zero writes.
Qwen3.8 uses its file I/O records. An incomplete-history warning means
the reported totals are lower bounds.

The drive line covers all workloads on the NVMe. Each disk refresh samples
the device independently of snapshot index hits. Since-boot counters come
from the kernel. Lifetime counters use the latest available SMART sample
from UDisks, whose age is displayed. OS caching and filesystem writes can
make these figures differ from the snapshot counters.

## Checking reuse

`aimgr llm cache verify CHAT` accepts a name or chat ID prefix. Use
`--model qwen4` or `--model qwen3.8` to disambiguate. Verification reads
existing measurements and never sends a message or loads a worker. For idle
chats the desktop reads Pi’s current prompt preview through an owner-only
runtime directory. It checks the socket peer against the active Pi process,
session hash and model. The preview uses Pi’s fixed next-message boundary.
Actual text and changes to tools or instructions can change the next match.
An offline or closed chat may have only the disk check available.

| Disk status | Meaning |
|---|---|
| Reusable | The full existing context matches a durable prefix. |
| Partial | Part of the existing context matches. The cold count gives the remainder. |
| Invalidated | The preview found zero matching disk tokens or the generation changed. |
| Incompatible | The stored fingerprint or data ABI differs from the worker’s. |
| Incomplete | The manifest, pool or labelled checkpoint pair failed inspection. Shared prefixes can still exist. |
| No snapshot | No saved record for this chat. Qwen4 may still match shared blocks. |
| Checking | The dashboard is rechecking changed storage in the background. |
| Unverified | There is insufficient evidence for a prompt-specific count. |

### Clearing saved snapshots

Choose one scope explicitly. Each command below runs a preview.

```sh
aimgr llm cache clear --model qwen4
aimgr llm cache clear --model qwen3.8
aimgr llm cache clear --model all
```

The preview counts chats and objects per model. The byte estimate counts shared
Qwen4 blocks once and Qwen3.8 files once when all hardlinks belong to the selected
snapshots. Database overhead and filesystem allocation can change the disk space
actually recovered. Use `--json` for exact payload counts.

To remove the snapshots, stop the selected workers and repeat the command with
`--apply`. Clear never stops a worker. For `--model all`, the command checks
both stores before deleting data. If a worker owns its store the operation
stops. Each store commits separately, so after an interruption run the preview
again to see what remains.

Clear removes published snapshots, shared blocks and unused objects in the
deployed Qwen4 chat database and the selected Qwen3.8 snapshot namespaces.
Pi transcripts, model weights, Qwen3.8 retirement records and write counters
stay intact. After clearing, the worker must rebuild the context on the next
request. The separate `aimgr flush qwen38` command saves buffered checkpoints
to disk.

### Managing individual snapshots

Each chat owns a manifest. Changing or compacting a chat replaces its
manifest after the new chain is complete. Other chats keep their references.
**Exclusive** follows **Disk bytes** and shows the portion used by this chat
alone, including logical manifest data for Qwen4. The shared portion remains
available as `shared_bytes` in JSON.
SQLite pages, indexes, free space and transient WAL files affect the actual
change in filesystem usage.

Use `aimgr llm cache show CHAT` to find the full 64-character ID. Preview
`aimgr llm cache delete CHAT_ID --model qwen4` or select `qwen3.8`. Deletion
keeps the Pi transcript. The next request can still reuse shared prefixes.
The preview counts exclusive payload bytes. Use `--apply` while the selected
worker is stopped. Qwen4 takes the exclusive tier lock and validates every
published chain before updating the database. Qwen3.8 clears the head under
the engine and chat locks, keeping the generation available for a cold fill.

Qwen4 saves new blocks incrementally without a fixed size limit. It reserves
24 GiB of free space on the AI NVMe and allows room for temporary writes.
The dashboard warns when less than 25 GiB is available.
A failed save preserves the last complete manifest. Unreferenced bytes can
include writes in progress, failed writes and objects superseded by compaction.
Review `aimgr llm cache gc --model qwen4` and apply it offline to reclaim those
objects. The store never ages out a published chat to make room.

Qwen3.8 keeps its existing compressed format. The user timer
`aimgr-qwen38-dedupe.timer` runs every 30 minutes on the AI host. It checks
engine locks, compares entire encoded files within each ABI and atomically
replaces duplicates with hardlinks. The final link owns the space. The timer
defers busy stores. To run a manual pass use `aimgr llm cache dedupe --model
qwen3.8 --apply` with the worker stopped.

### Cleaning test caches and orphaned labels

Run `aimgr llm cache clean` on the desktop. The default dry run checks the deployed
stores and fresh local Pi session headers. Review the IDs, sizes and lock status.
Use `--apply` with the same filters to rescan and remove eligible files. The
reported size is the sum of file lengths. Physical space recovered may differ.

| Category | Eligible entries |
|---|---|
| `synthetic` | Qwen3.8 qualification, capacity and XML benchmark caches with recognised fixture metadata |
| `diagnostics` | Qwen3.8 model-switch test caches matching the original diagnostic directory and session naming pattern |
| `orphaned` | Legacy Qwen4 pool labels without a matching local session or intact checkpoint chain in a verified pool |

Use `--category` repeatedly or restrict the model with `--model`. For example,
`aimgr llm cache clean --model qwen3.8 --apply` covers both Qwen3.8 categories.
`aimgr llm cache clean --category orphaned --json` previews Qwen4 label cleanup.
Empty Pi sessions containing only settings are hidden automatically when
there is no worker or snapshot record. All transcript files are preserved.

Qwen4 can remain loaded. Cleanup checks the idle worker's model, active requests,
live sessions and cache revision. It skips live session labels. If the worker
is busy or its state cannot be confirmed, retry when it is idle. The cleaner
moves each candidate aside and rechecks the file identity and pool metadata
before deleting the staged file. A fresh label published by the worker wins.
An interrupted move is recovered on the next applied label cleanup. The
shared pool and journal are never edited.

Qwen3.8 still requires an unlocked store and retains retirement markers and
lifetime write counters. Cleanup never stops a worker. Use the desktop that
owns the Pi sessions. Another computer's transcript directory is outside
local discovery.

An applied run returns 1 if any candidates were blocked. Inspection or cleanup
errors return 2. A partial run can be repeated. JSON includes the entries,
blocked count, eligible bytes, removed bytes and any errors.

### Incremental verification

The desktop stores derived metadata under `$XDG_CACHE_HOME/aimgr/kv`
(default `~/.cache/aimgr/kv`). The directory is private and records are replaced
atomically. These files contain session metadata, paths, fingerprints and
counts. They omit prompt text, tool arguments, model responses and API keys.
Removing the index leaves the snapshots intact. The next inventory rebuilds
it. Old prompt measurements require a fresh Pi preview to replace.

The reader checks both storage revisions over one SSH connection while
reading local session metadata. It checks Qwen4’s deployment, pool file
identities, journal and label tips, and Qwen3.8’s contract, manifests and
block headers. Changed stores undergo a full metadata scan in parallel.
The dashboard shows provisional rows during this work. One-shot JSON and
list commands wait for completion. The index accepts a full scan only when
before and after revisions agree. It also rebuilds after 24 hours.
`aimgr llm cache audit` bypasses the index.

Pi hashes the projected request after applying its context transformations.
It records the branch, instructions, tool definitions and transcript identity
as digests alongside the worker revision and match counts. A worker preview
uses the engine's own token and media keys. The Qwen3.8 worker repeats its
scratch lookup from zero with the GPU bank and buffered tail excluded.
The CLI checks the session, model and cache revision before using a preview.
A previously confirmed disk count can be shown for a closed session while
the recorded store, deployment, client, project and transcript still match.
A Qwen4 journal change can require rechecking multiple chats because the
pool is shared. Qwen3.8 records are scoped to their own manifest and blocks.

Old snapshots without prompt evidence keep their storage status in the
details view. For those entries the dashboard cannot prove reuse by counting
files or subtracting the last published size from the context. No background
generation or replay of a private chat is required.

For legacy pools, the Qwen4 probe indexes the journal once, follows parent links to depth zero
and checks the block and checkpoint headers for the surviving prefix. It
uses the first recoverable labelled branch in worker order. It compares the
store fingerprint with a qualified fingerprint keyed by deployment identity.
After a deployment change, qualify the worker independently before adding
its `deployment_id` and expected fingerprint to `kv_cache_store.QUALIFIED`.
Qwen3.8 uses the active data ABI or the matching aimgr registry contract.

## Storage audit

`aimgr llm cache audit` uses the SSH storage probes without querying live workers.
It checks Qwen4 manifests or legacy pool files, recomputes the SHA-256 of the ordered
RKVJ1 fingerprint fields and checks the Qwen3.8 published manifests. These
checks leave the model weights and KV payloads untouched. Use
`aimgr llm cache vllm audit --verify` for Qwen3.8 payload verification.

Exit code 0 means no findings. Code 1 means a finding or an unmatched chat
filter. Code 2 means the inspection could not complete. In JSON, see
`workers.<model>.findings` and the top-level `errors` array.

## Qwen4

The active user service specifies the snapshot mount. It can keep an older
compatible store after the executable changes. The dashboard follows that mount
and counts allocated database files once. For the chat store, the reader
checks the tier fingerprint, manifest lengths, checkpoint tips and object
membership in a consistent SQLite read transaction. Payload decompression
and checksums run on restore. Disk tok still requires prompt evidence.

For legacy fixed pools, the reader counts allocated pool files once. The amount
includes preallocated space. Per-chat **Disk bytes** includes the label file
and each distinct block and checkpoint slot reachable from its saved references.
The reader follows parent links in the journal, counts each surviving slot once
per label, and includes slot headers and alignment. It retains the breakdown
in the inventory index and exposes it in `disk_usage` in JSON and in
`aimgr llm cache show CHAT`. A broken chain can still reference occupied slots.
When all references have been evicted, only the label size remains.

Chats can share the same slots. Adding up rows can double-count storage, and
deleting a label leaves the shared pool allocated. A chat with no label may
still benefit from another chat’s matching prefix.

**Indexed** means a label exists on disk. The label's modification time appears
in the detail view. **Live** means the worker returned a session record, which
may be idle. The detail view shows resident blocks under Memory and the
worker’s resume length under Resume. This can overlap Disk tok. The next prompt can
reuse fewer tokens if its prefix has changed. A dash represents missing data.

The dashboard matches native labels against the SHA-256 of each local Pi
session ID. The storage audit needs only the session header for project lookup.
Missing local matches stay visible by hash. Add `--sessions-root PATH` for a
different session location or use `--no-sessions` to skip local lookup.
Treat output as private because it can include project paths and chat IDs.

## Qwen3.8

The dashboard checks the published generation and block inventory. It hides
token counts for incomplete or changing snapshots. When Pi publishes fresh
residency data, the dashboard matches the cache namespace, chat and generation
before showing RAM or VRAM. The detailed [snapshot guide](radiance-chat-storage.md)
describes coverage, refreshes and Qwen3.8 cleanup.

`aimgr llm cache vllm` and the original `qwen-radiance-cache` share the Qwen3.8 CLI.
Existing Pi hooks, automation and JSON formats continue to use that interface.
