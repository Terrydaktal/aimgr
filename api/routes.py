"""Public workload routes and the private paths spoken by each engine."""

MANAGER_SCHEDULING = "/v1/manager/scheduling"
MANAGER_HEALTH = "/v1/manager/health"
WORKERS = "/v1/manager/workers"
WORKER = WORKERS + "/{worker}"
WORKER_ACTIONS = {WORKER + "/" + op: op for op in ("load", "unload", "drain", "resume")}
TELEMETRY = "/v1/manager/telemetry"
STREAM = TELEMETRY + "/stream"
CHAT_HEALTH = "/v1/chat/health"
CHAT_MODELS = "/v1/chat/models"

# Raw prompts and chat messages have different wire formats in both engines.
CHAT = {
    "/v1/chat/completions": "/v1/chat/completions",
    "/v1/chat/text-completions": "/v1/completions",
}
NATIVE = {
    "/v1/chat/cache/preview": "/v1/chat/completions/cache-preview",
    "/v1/chat/cache/prefetch-snapshot": "/v1/chat/completions/prefetch-snapshot",
    "/v1/chat/warm-tool-grammar": "/v1/chat/completions/warm-tool-grammar",
}
LEGACY = {
    "/v1/chat/tokenize": "/tokenize",
    "/v1/chat/prepare-compaction": "/qwen/prepare-compaction",
    "/v1/chat/cache/check-reuse": "/qwen/check-cache-reuse",
    # Older callers supply their own ABI. Keep that check on this route only.
    "/v1/chat/priority": "/qwen-radiance/priority",
}
READ = {
    CHAT_HEALTH: "/health",
    "/v1/chat/stats": "/stats",
    "/v1/chat/sessions": "/sessions",
    CHAT_MODELS: "/v1/models",
}
AUDIO = {
    "/v1/transcription/" + op: "/transcribe_" + op
    for op in ("raw", "segments", "batch")
}
AUDIO_CAPABILITIES = "/v1/transcription/capabilities"
SCHEDULING = "/v1/chat/scheduling"
RESUME = "/v1/chat/resume"
IMAGES = "/v1/images/"
FRAME_ACTIONS = {IMAGES + op: op for op in ("capabilities", "upload", "release")}
IMAGE_WORKERS = {
    "clip/embed": "clip",
    "face/detect": "face",
    "ocr/detect": "paddle",
    "ocr/recognize": "ocr",
}
# Only image workers consume frame leases. Text embeds a list in one POST.
WORKLOADS = {
    IMAGES + op + suffix: name
    for op, name in IMAGE_WORKERS.items()
    for suffix in ("", "/batch")
}
WORKLOADS["/v1/text/embed"] = "minilm"
UPSTREAM = {
    **READ,
    **CHAT,
    **NATIVE,
    **AUDIO,
    **LEGACY,
    **{p: "/infer/batch" if p.endswith("/batch") else "/infer" for p in WORKLOADS},
}
# Accept the original URLs without redirecting uploads, replaying requests or
# giving aliases separate queues. New clients use the workload paths above.
ALIASES = {
    **{old: path for path, old in (READ | AUDIO | LEGACY | NATIVE).items()},
    "/v1/completions": "/v1/chat/text-completions",
    "/v1/health": CHAT_HEALTH,
    "/v1/telemetry": TELEMETRY,
    "/v1/telemetry/stream": STREAM,
    "/v1/chat/check-cache-reuse": "/v1/chat/cache/check-reuse",
    **{"/v1/frames/" + action: path for path, action in FRAME_ACTIONS.items()},
    **{
        "/v1/" + path.removeprefix(IMAGES): path
        for path in WORKLOADS
        if path.startswith(IMAGES)
    },
    "/v1/vision/capabilities": IMAGES + "capabilities",
    "/v1/vision/frames": IMAGES + "upload",
    "/v1/vision/release": IMAGES + "release",
    **{
        "/v1/vision/" + name + ("/batch" if p.endswith("/batch") else ""): p
        for p, name in WORKLOADS.items()
    },
}


def canonical(path):
    return ALIASES.get(path, path)


def upstream(path):
    path = canonical(path)
    return UPSTREAM.get(path, path)


def routes(workers):
    """Yield each enabled public method/path and its compatibility aliases."""
    get = {
        *EXTRA_GET,
        *READ,
        AUDIO_CAPABILITIES,
        MANAGER_HEALTH,
        MANAGER_SCHEDULING,
        WORKERS,
        WORKER,
        TELEMETRY,
        STREAM,
        SCHEDULING,
        IMAGES + "capabilities",
    }
    post = {
        *EXTRA_POST,
        *WORKER_ACTIONS,
        *CHAT,
        *LEGACY,
        *NATIVE,
        *AUDIO,
        SCHEDULING,
        RESUME,
        IMAGES + "upload",
        IMAGES + "release",
    }
    post.update(
        path
        for path, name in WORKLOADS.items()
        if workers.get(name, {}).get("adapter") == "python"
    )
    for method, paths in (("GET", get), ("POST", post)):
        for path in sorted(paths):
            yield method, path
        for alias, target in ALIASES.items():
            if target in paths:
                yield method, alias


# Extensions to the public contract. Parameterised paths are registered once.
MANAGEMENT = "/v1/manager/"
EXTRA_GET = {
    MANAGEMENT + route
    for route in (
        "capabilities",
        "models",
        "models/{model}",
        "jobs",
        "jobs/{job}",
        "scheduling/policy",
        "scheduling/queue",
        "scheduling/reservations",
        "telemetry/history",
        "events",
        "openapi.json",
    )
} | {"/v1/text/capabilities", "/v1/chat/cache/snapshots", "/v1/chat/cache/statistics"}
EXTRA_POST = {
    MANAGEMENT + "jobs/{job}/cancel",
    MANAGEMENT + "scheduling/reservations",
    MANAGEMENT + "scheduling/reservations/{token}/release",
    "/v1/chat/cache/flush",
}


def public_routes(workers):
    return sorted(
        (method, path) for method, path in routes(workers) if path not in ALIASES
    )
