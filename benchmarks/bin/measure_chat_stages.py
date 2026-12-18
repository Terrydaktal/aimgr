"""Stream a synthetic shared prefix twice through the currently loaded aimgr chat model."""

import argparse
import json
import time
import urllib.request


def measure(model, words, tokens, suffix):
    prompt = "The river follows a long winding path. " * max(1, words // 7)
    payload = {
        "model": model,
        "temperature": 0,
        "stream": True,
        "max_tokens": tokens,
        "stream_options": {"include_usage": True},
        "messages": [
            {
                "role": "user",
                "content": prompt
                + "\nExplain river erosion in detail. Example "
                + str(suffix),
            }
        ],
    }
    start = time.monotonic()
    events = []
    usage = {}
    with urllib.request.urlopen(
        urllib.request.Request(
            "http://127.0.0.1:18000/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        ),
        timeout=180,
    ) as r:
        for line in r:
            if not line.startswith(b"data:") or b"[DONE]" in line:
                continue
            row = json.loads(line[5:])
            if row.get("error"):
                raise RuntimeError("stream failed")
            if row.get("usage"):
                usage = row["usage"]
            for item in row.get("choices", []):
                delta = item.get("delta", {})
                if any(
                    delta.get(k) for k in ("content", "reasoning_content", "reasoning")
                ):
                    events.append(time.monotonic())
    if not events:
        raise RuntimeError("no streamed text")
    # Limit output to numerical engine counters. A completion can contain
    # additional per-message metadata which does not belong in benchmark results.
    summary = {
        k: usage[k]
        for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        if type(usage.get(k)) is int
    }
    summary["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get(
        "cached_tokens"
    )
    summary["timings_ms"] = {
        k: v
        for k, v in (usage.get("qwen_request_timing") or {}).items()
        if k.endswith("_ms") and type(v) in (int, float)
    }
    if model.startswith("qwen4"):
        with urllib.request.urlopen(
            "http://127.0.0.1:18000/v1/chat/stats", timeout=3
        ) as r:
            stats = json.load(r)
        summary["engine"] = {
            k: stats[k]
            for k in (
                "draft_accept",
                "steps_decode",
                "steps_prefill",
                "step_ns_decode_recent",
                "prefix_hit_rate",
            )
            if type(stats.get(k)) in (int, float)
        }
    return dict(
        model=model,
        trial=suffix,
        first_ms=round((events[0] - start) * 1000, 2),
        chunks=len(events),
        first_32_chunks_ms=round(
            (events[min(31, len(events) - 1)] - events[0]) * 1000, 2
        ),
        elapsed_ms=round((time.monotonic() - start) * 1000, 2),
        usage=summary,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--words", type=int, default=4096)
    parser.add_argument("--tokens", type=int, default=160)
    args = parser.parse_args()
    for n in (1, 2):
        print(json.dumps(measure(args.model, args.words, args.tokens, n)), flush=True)
