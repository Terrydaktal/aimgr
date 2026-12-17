"""Desktop cache command help, including when no engines are installed."""

HELP = """NAME
    kv-cache - inspect Qwen KV caches and saved checkpoints through aimgr

SYNOPSIS
    kv-cache clear --model qwen4|qwen3.8|all [--dry-run | --apply] [--json]
    kv-cache delete CHAT_ID --model qwen4|qwen3.8 [--apply]
    kv-cache gc --model qwen4 [--apply]
    kv-cache dedupe --model qwen3.8 [--apply]
    kv-cache [OPTIONS] [status | list | show CHAT | verify CHAT | watch | audit]
    kv-cache clean [--category synthetic|diagnostics|orphaned] [--dry-run | --apply]
    kv-cache vllm [QWEN3.8 OPTIONS AND COMMAND]

DESCRIPTION
    Inspect chat-owned snapshots on both models and manage shared data
    without loading a worker. Legacy Qwen4 pools can also be inspected.

OPTIONS
    --model all|qwen4|qwen3.8   Filter workers (default all).
    --host ai|local             Inspect ai over SSH or run on the AI host.
    --chat CHAT                 Filter by chat name, hash prefix or project.
    --sessions-root PATH        Local Pi session root, repeatable.
    --no-sessions               Skip desktop and Opsec Pi session discovery.
    --category NAME             Restrict clean to a category, repeatable.
    --dry-run                   Preview maintenance (default).
    --apply                     Apply the requested maintenance operation.
    --once                      Print one snapshot even on a terminal.
    --json                      Emit JSON, one object per refresh in watch mode.
    --interval SECONDS          Watch refresh interval, 1 to 60 (default 5).
    --count N                   Watch refresh limit, zero means unlimited.
    -h, --help                  Show this help.

OPERATION
    Terminal status opens the dashboard. Scroll with arrows or Page Up/Down,
    use Home/End for the first/last columns, r to refresh and q to exit.
    Default desktop discovery includes Pi workspaces in a running Opsec VM.
    List prints once. Show expands
    matching records. Watch refreshes live data and rescans disk every 30s.
    Audit checks Qwen4 pool files and fingerprint metadata plus Qwen3.8
    snapshot manifests. It does not load either worker or verify payload bytes.
    Disk status compares the current prompt with durable checkpoints only.
    Cold tok is the context to recompute after a disk-only restore. A dash
    means no reliable count. GPU, RAM and disk counts overlap. Details also
    show the physical inventory and remaining live prefill separately.
    Disk bytes counts compressed objects and manifest data. Exclusive
    counts the portion used by this chat alone. Reads and Writes count
    cumulative snapshot transfers, including prefetches. Clearing saved
    snapshots preserves the recorded totals. Drive counters cover all apps.
    A stored snapshot can occupy disk space after prompt invalidation.
    Clear previews removal of all saved snapshots for the selected model
    or both models. Specify --model explicitly. Stop the selected workers
    before using --apply. Pi history and model weights stay intact.
    Delete requires a full 64-character ID and an explicit model. It leaves
    the transcript intact. GC collects unpublished Qwen4 objects. Dedupe
    shares identical Qwen3.8 files. Stop the relevant worker before applying
    these operations. Clean never retires a published Qwen4 manifest.
    Clean checks local Pi sessions and worker locks. It removes recognised
    Qwen3.8 test and diagnostic snapshots and orphaned Qwen4 labels without
    intact checkpoint chains. Loaded Qwen4 can stay idle during label cleanup.
    Qwen3.8 cleanup skips locked stores. Empty local sessions without snapshots
    are hidden automatically. Use --model to limit cleanup.
    Use kv-cache vllm --help for Qwen3.8 audit and maintenance commands.

EXAMPLES
    kv-cache
    kv-cache --model qwen4 list
    kv-cache show 1234abcd
    kv-cache verify 1234abcd
    kv-cache audit
    kv-cache clear --model all
    kv-cache clean
    kv-cache clean --category synthetic --apply
    kv-cache vllm audit
    kv-cache watch --json --count 3

FILES
    ~/.cache/aimgr/kv/ holds private derived indexes (respects XDG_CACHE_HOME).
    ~/.config/aimgr/registry.json on the AI host identifies the native service.
    Local Pi sessions supply titles, projects and last-turn token counts.

PATHS
    Desktop and AI host use aimgr at 127.0.0.1:18000. The desktop uses the
    existing aimgr tunnel. Disk inspection follows the deployed snapshot mount.

SECURITY NOTES
    Clean preserves Pi transcripts and shared Qwen4 pool files.
    Snapshot inspection is read-only. The vllm subcommand retains its existing
    explicit flush, compact and purge-tests operations.
    Output may include project directories and chat identifiers.

EXIT STATUS
    0  Inspection complete, including unloaded workers.
    1  No matching chat, audit found issues or clean --apply skipped busy files.
    2  Ambiguous verification selector, invalid arguments or incomplete inspection.
    130  Interrupted.

AUTHORS
    Qwen R9700 inference lab maintainers.
"""

VLLM_HELP = """NAME
    qwen-radiance-cache - live chat cache dashboard and snapshot inspection

SYNOPSIS
    qwen-radiance-cache [OPTIONS] [status]
    qwen-radiance-cache [OPTIONS] show CHAT
    qwen-radiance-cache [OPTIONS] audit [--verify]
    qwen-radiance-cache [OPTIONS] watch [--interval SECONDS] [--count N]
    qwen-radiance-cache [OPTIONS] list [--json]
    qwen-radiance-cache [OPTIONS] flush --identity-json JSON [--timeout SECONDS]
    qwen-radiance-cache [OPTIONS] purge-tests [--dry-run] [--json]
    qwen-radiance-cache [OPTIONS] memory [--refresh | --map] [--json]

DESCRIPTION
    For the combined Qwen4 and Qwen3.8 dashboard run kv-cache.
    This Qwen3.8 tool shows labelled snapshots and local Pi chats across profiles,
    including chats with no snapshot. Show the PID and local port of each active
    Pi process. Inspect published-block completeness, context counters, compressed/
    raw/allocated sizes, buffered RAM tails, tensor groups, old generations,
    abandoned temporary files, unreferenced blocks, and duplicate-content candidates.

OPTIONS
    --host HOST           SSH host (default: ai); local reads this machine.
    --cache-root PATH     Cache root on the selected host.
    --abi SHA256          Inspect one ABI namespace instead of all namespaces.
    --chat CHAT           Filter by chat ID prefix, session ID, title, or directory.
    --sessions-root PATH  Pi remote root, profile root, or sessions directory; repeatable.
    --no-sessions         Inspect remote cache only, without local chat discovery.
    --stale-after SECONDS Flag old unreferenced blocks (default: 300 seconds).
    --verify              Stream/decompress payloads and check SHA-256 checksums.
    --json                Emit structured JSON; watch emits one object per line.
    --once                Print one snapshot instead of the terminal dashboard.
    --interval SECONDS    Live display/read interval, 0.1-60 seconds (default: 0.1).
    --count N             Stop watch after N refreshes; zero means until Ctrl-C.
    --inventory-interval SECONDS
                          Background disk audit interval, at least 5 seconds (default: 30).
    --telemetry-state PATH
                          Use this Pi shared telemetry directory instead of host discovery.
    --identity-json JSON  Exact chat/generation identity for a mutating hook.
    --timeout SECONDS     Wait up to this long for a live backend tail flush.
    --dry-run             Preview purge-tests without changing the cache.
    --refresh             Refresh the memory buffer inventory; wait up to 5 seconds.
    --map                 Request an allocator map with free block sizes and owners.
                          Requests within 10 seconds share the latest map.
    -h, --help            Show this help.

OPERATION
    On a terminal, status opens a full-screen live dashboard. q or Escape exits;
    arrow/Page keys scroll rows and columns, r refreshes disk inventory, and i
    shows audit issues. --once, --json, or redirected output prints one snapshot.
    show expands a chat's generations, tensor groups,
    missing blocks and diagnostic paths. audit highlights issues and returns a
    nonzero status for warnings/errors. watch uses Pi's existing singleton telemetry
    and reads it every 100 ms. Scheduler/round events retain their native cadence;
    Disk-head checks and temperature probes retain their existing 1-second cadence.
    Disk sizes, cumulative traffic, local Pi metadata and audit issues refresh on
    a separate background timer; their inventory age is shown explicitly.
    Reopening reuses a private inventory up to 10 minutes old while live counters
    remain current. Inventories older than the refresh interval are rescanned in
    the background. Local chat names/context appear before a cold disk scan ends.
    Lifetime disk traffic includes deleted chats and old data ABIs, using durable
    counters and the retirement ledger. It is not reset by a purge or compaction.
    purge-tests removes Synthetic release smoke and Synthetic relay probe caches
    labelled with a qualification directory. It skips tests still in use and keeps
    tiny deletion markers/write counters. It never removes Pi transcripts.
    watch --json emits cache-live:v1 records containing telemetry, inventory and
    derived chat counters. It does not launch an SSH command on each display tick.
    Fast scans check headers under brief non-blocking chat locks. Busy chats are
    labelled BUSY. Full verification runs outside these locks and reports races.
    The dashboard shows CACHED when there are no cold tokens, PARTLY CACHED when
    some context is cold (including one token), and COLD when all context is cold.
    Unknown coverage is shown as CACHE UNKNOWN, not assumed to be cold or cached.
    CHECKPOINT PENDING is separate: a newer buffered tail awaits disk publication.
    The live counters clear it when that tail becomes durable. Generating/waiting
    phases and audit warnings remain visible alongside these coverage labels.
    Chat names occupy the first column, followed by state and the chat ID/ABI.
    Extra disk objects remain visible; orphan assessment waits for publication.
    In a one-shot audit, SAVED describes a healthy published checkpoint.
    Live request phases show activity; newer turn counts alone do not imply writes.
    A response-end checkpoint excludes the final sampled token until it is processed,
    so an idle saved chat can correctly show one cold token.
    Block coverage measures the published manifest, not an exact token restore
    percentage. Published tokens and the last recorded Pi turn are separate
    counters; the hybrid model may reuse fewer tokens than either counter.
    memory reads the backend's shared one-second allocation report, without
    scanning chats or snapshots. It separates live tensor allocations, allocator
    reservations, fragmentation, peaks and known buffer sizes. --refresh requests
    one metadata-only buffer inventory; multiple requests share the reporter.
    Unused reservations are not a promise of safely reclaimable VRAM.

EXAMPLES
    qwen-radiance-cache
    qwen-radiance-cache --once
    qwen-radiance-cache show drainer
    qwen-radiance-cache audit
    qwen-radiance-cache audit --verify --json
    qwen-radiance-cache watch --interval 0.1
    qwen-radiance-cache purge-tests --dry-run
    qwen-radiance-cache purge-tests
    qwen-radiance-cache --abi SHA256 flush --identity-json '{...}'
    qwen-radiance-cache --host local --cache-root /path/to/cache status
    qwen-radiance-cache memory
    qwen-radiance-cache memory --refresh --json
    qwen-radiance-cache memory --map

FILES
    /mnt/ai-nvme/llm/qwen/snapshots/qwen3.8/<ABI>/data/qwen-chat-cache-v1/<CHAT>/chat.json
    /mnt/ai-nvme/llm/qwen/snapshots/qwen3.8/<ABI>/data/qwen-chat-cache-v1/<CHAT>/generations/<GEN>/*.qkv
    /mnt/ai-nvme/llm/qwen/snapshots/qwen3.8/<ABI>/data/qwen-chat-cache-v1/<CHAT>/io.json
    snapshot-retirements.json: durable numeric traffic history for deleted caches
    Local Pi sessions: <PROJECT>/.pi/sessions/*.jsonl
    Legacy Pi sessions: agent-<PORT>/sessions/<PROJECT>/*.jsonl
    Active Pi markers: agent-<PORT>/radiance-active/<PID>.json
    Tail residency: /dev/shm/qwen-radiance-snapshot-tail.json
    Shared Pi telemetry: $XDG_RUNTIME_DIR/qwen-radiance-gpu-temperature/<HOST-HASH>/
    Combined live snapshot: telemetry-v1.json
    Reusable disk inventory: inventory-<SCOPE-HASH>.json in the same private directory
    Flush control: /dev/shm/qwen-radiance-snapshot-control-v1/
    Memory report/control: /dev/shm/qwen-radiance-memory-v1/

PATHS
    Default remote root:
      /mnt/ai-nvme/llm/qwen/state/qwen3.8
    Default local Pi root:
      ~/.local/state/qwen-r9700/pi-remote
    Default project root:
      ~/tasks/*/.pi/sessions
      ~/Dev/inference/.pi/sessions

SECURITY NOTES
    status/show/audit/watch never delete, repair, or create cache files. The live
    dashboard registers an owner-only heartbeat with Pi's existing telemetry
    monitors; monitors and hardware probes remain shared across all windows.
    SSH sends
    the inspector source, not model payloads. Symlinks are skipped/reported. Payload
    verification requires zstd on the storage host. Duplicate candidates use
    recorded content hashes; --verify checks the actual decoded bytes. Allocated
    bytes are stat block counts, not unique physical Btrfs/reflink ownership.
    Activity markers contain only chat identity, PID, port, and process start time;
    the PID and start time must still match a same-user live Pi process.
    compact and flush with --identity-json are reserved for authenticated Pi
    hooks and exact operator requests; both require --abi. Flush talks only to
    the live backend through an owner-only tmpfs control directory.
    memory reads sizes and counters only. --refresh writes an owner-only tmpfs
    request; it never profiles GPU execution, clears caches, or reads tensor values.

EXIT STATUS
    0  Scan completed (status/show may display issues).
    1  audit found warnings or errors.
    2  Invalid arguments, inaccessible storage, unavailable memory report, or SSH failure.
    130 Interrupted watch.

AUTHORS
    Qwen R9700 inference lab maintainers.
"""


def vllm_help(prog):
    return VLLM_HELP.replace("qwen-radiance-cache", "kv-cache vllm").replace("kv-cache", prog)
