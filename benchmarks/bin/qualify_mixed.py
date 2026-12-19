"""Opt-in, bounded mixed inference test on the manager host. Emit aggregate JSONL only."""

import argparse
import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import re
import time
import urllib.request
from urllib.parse import urlencode

ROUTES = {
    "clip": "clip/embed",
    "paddle": "ocr/detect",
    "ocr": "ocr/recognize",
    "face": "face/detect",
}
BASE = "http://127.0.0.1:18000/v1/"


def emit(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def call(path, data=None, mime="application/json", **headers):
    req = urllib.request.Request(
        BASE + path,
        data=data,
        headers={
            "Content-Type": mime,
            "X-Aimgr-Client": "aimgr-check",
            "X-Aimgr-Profile": "user",
            **headers,
        },
    )
    with urllib.request.urlopen(req, timeout=150) as reply:
        raw = reply.read()
        return json.loads(raw) if raw else None


def timed(fn, *args, **kwargs):
    start = time.monotonic()
    result = fn(*args, **kwargs)
    return result, round(time.monotonic() - start, 4)


def speech_packet(clips):
    meta = {
        "batch_size": len(clips),
        "items": [
            {"length": len(c), "sha256": hashlib.sha256(c).hexdigest()} for c in clips
        ],
    }
    if (
        len({i["sha256"] for i in meta["items"]}) != len(clips)
        or not 1 <= len(clips) <= 16
    ):
        raise ValueError("Need 1–16 different recordings")
    return b"ASR1\n" + json.dumps(meta).encode() + b"\n" + b"".join(clips)


def words(string):
    return re.findall(r"\w+", string.casefold())


def errors(expected, actual):
    ref, hyp = words(expected), words(actual)
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        row = [i]
        for j, b in enumerate(hyp, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (a != b)))
        prev = row
    return prev[-1], len(ref)


def transcript(result):
    return " ".join(s["text"] for s in result["segments"])


def speech(clips):
    result = call(
        "transcription/batch", speech_packet(list(clips)), "application/octet-stream"
    )
    seen = result["results"]
    if set(seen) != {hashlib.sha256(c).hexdigest() for c in clips} or any(
        "error" in r for r in seen.values()
    ):
        raise ValueError("Missing or failed transcription")
    texts = [transcript(seen[hashlib.sha256(c).hexdigest()]) for c in clips]
    err, total = map(
        sum, zip(*(errors(r, t) for r, t in zip(clips.values(), texts, strict=True)))
    )
    if not total or not any(texts) or not result["gpu_widths"]:
        raise ValueError("Empty speech result or reference")
    return {
        "wer": round(err / total, 4),
        "widths": result["gpu_widths"],
        "digest": hashlib.sha256(json.dumps(texts).encode()).hexdigest(),
    }


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / math.sqrt(sum(x * x for x in a) * sum(x * x for x in b))


def infer(name, frames, precision="fp32"):
    if name == "minilm":
        texts = [
            f"GPU measurement {time.monotonic_ns()} {i} " + ("example " * 110)
            for i in range(96)
        ]
        out = call("text/embed", json.dumps({"texts": texts}).encode())
        if len(out["embeddings"]) != len(texts) or any(
            len(x) != 384 for x in out["embeddings"]
        ):
            raise ValueError("Invalid embeddings")
        return {"rows": len(texts), "hits": out.get("cache_hits")}
    packet = json.dumps(list(map(len, frames))).encode() + b"\n" + b"".join(frames)
    lease = call("images/upload", packet, "application/octet-stream")["lease"]
    try:
        opts = dict(
            lease=lease,
            indices=list(range(len(frames))),
            size=len(frames),
            precision=precision,
        )
        data = call("images/" + ROUTES[name] + "/batch", json.dumps(opts).encode())
        rows = sorted(data["items"], key=lambda r: r["index"])
        if [r["index"] for r in rows] != opts["indices"]:
            raise ValueError("Missing image result")
        if name == "face":
            vectors = [r["faces"][0]["embedding"] for r in rows if r["faces"]]
            if len(vectors) != len(frames) or any(len(v) != 512 for v in vectors):
                raise ValueError("Positive face fixture failed")
            return {"vectors": vectors}
        if name == "clip":
            return {"vectors": [r["embedding"] for r in rows]}
        if name == "paddle":
            return {"detected": [r["text_detected"] for r in rows]}
        return {
            "words": [
                words(" ".join(line["text"] for line in r["lines"])) for r in rows
            ]
        }
    finally:
        call("images/release", b"", **{"X-Frame-Lease": lease})


def compare(ref, new):
    if "vectors" in ref:
        agreement = min(
            cosine(a, b) for a, b in zip(ref["vectors"], new["vectors"], strict=True)
        )
        if not math.isfinite(agreement) or agreement < 0.99:
            raise ValueError("Vector disagreement")
        return round(agreement, 6)
    return new == ref


def idle(state):
    return not state["handover"]["waiting_chat"] and not any(
        w["active"] or w["queued"] or w["transition"] for w in state["workers"].values()
    )


def sample():
    return call("manager/scheduling")


def available():
    return (
        int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
        // 1024
    )


def resume(model):
    return call("chat/resume?" + urlencode({"model": model}), b"")


def sustained(clips, frames, baseline, seconds):
    # Keep one request in each lane. Stop at a bounded deadline or when chat arrives.
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        audio = pool.submit(speech, clips)
        pending = {}
        counts = {"clip": 0, "minilm": 0}
        overlap = False
        start = time.monotonic()
        while time.monotonic() - start < seconds and not audio.done():
            status = sample()["handover"]
            if status["waiting_chat"]:
                break
            overlap |= {"clip", "minilm", "whisper"}.issubset(
                status["background_workers"]
            )
            for name in counts:
                if name in pending and pending[name].done():
                    pending.pop(name).result()
                    counts[name] += 1
                if name not in pending:
                    pending[name] = pool.submit(infer, name, frames)
            time.sleep(0.02)
        for name, task in pending.items():
            task.result()
            counts[name] += 1
        same = audio.result()["digest"] == baseline["digest"]
        emit(
            triple_overlap=overlap,
            completed=counts,
            same_transcript=same,
            seconds=round(time.monotonic() - start, 3),
        )
        if not overlap or not same:
            raise RuntimeError("Concurrent speech, image and text check failed")


def run(opts):
    manifest = map(json.loads, opts.manifest.read_text().splitlines())
    clips = {}
    for item in manifest:
        if 3 <= item["duration_s"] <= 27 and item["reference"]:
            audio = (
                opts.manifest.parent / "clips" / Path(item["audio"]).name
            ).read_bytes()
            clips[audio] = item["reference"]
        if len(clips) == 16:
            break
    if len(clips) != 16:
        raise ValueError("Need 16 labelled clips")
    faces = [file.read_bytes() for file in opts.face]
    frames = [file.read_bytes() for file in opts.frame]
    labels = json.loads(opts.labels.read_text()) if opts.labels else None
    if labels is not None and (
        len(labels) != len(frames)
        or not all(isinstance(t, str) and words(t) for t in labels)
    ):
        raise ValueError("Provide one non-empty expected string per image")
    rows = call("manager/workers")["workers"]
    model = rows["qwen4"]["model"]
    state = sample()
    if (
        call("manager/scheduling/reservations")["reservations"]
        or not idle(state)
        or state["handover"]["return_worker"]
        or available() < 14336
        or rows["qwen4"]["state"] != "ready"
        or any(r["state"] != "offline" for n, r in rows.items() if n != "qwen4")
    ):
        raise SystemExit("Requires idle Qwen4 alone and 14 GiB available RAM")
    emit(build=call("manager/health")["build"], ram_available_mib=available())
    try:
        clip = next(iter(clips))
        warmup, load = timed(call, "transcription/segments", clip, "audio/wav")
        emit(park_and_first_clip_s=load, segments=len(warmup["segments"]))
        for width in opts.widths:
            out, wall = timed(speech, dict(list(clips.items())[:width]))
            emit(width=width, wall_s=wall, wer=out["wer"], actual=out["widths"])
        if opts.beams:
            for beam in (1, 2, 4):
                wrong = total = 0
                start = time.monotonic()
                for raw, ref in list(clips.items())[:4]:
                    result = call(
                        f"transcription/segments?beam_size={beam}&language=en",
                        raw,
                        "audio/wav",
                    )
                    err, count = errors(ref, transcript(result))
                    wrong += err
                    total += count
                emit(
                    beam=beam,
                    wer=round(wrong / total, 4),
                    seconds=round(time.monotonic() - start, 3),
                )
        reference, serial = timed(speech, clips)
        emit(serial_speech_s=serial, widths=reference["widths"], wer=reference["wer"])
        for name in opts.workers:
            if (
                not idle(sample())
                or sample()["handover"]["return_worker"] != "qwen4"
                or available() < 8704
            ):
                raise RuntimeError("Workload changed or insufficient host memory")
            images = faces if name == "face" else frames
            baseline, cold = timed(infer, name, images)
            device = call("manager/workers")["workers"][name]["device"]
            warm, alone = timed(infer, name, images)
            emit(
                worker=name,
                device=device,
                cold_s=cold,
                serial_s=alone,
                agreement=compare(baseline, warm),
            )
            if labels and name in ("ocr", "paddle"):
                if name == "ocr":
                    matched = sum(
                        words(ref) == actual
                        for ref, actual in zip(labels, warm["words"], strict=True)
                    )
                else:
                    matched = sum(warm["detected"])
                emit(worker=name, matched=matched, labels=len(labels))
                if matched != len(labels):
                    raise RuntimeError(f"{name} labelled text mismatch")
            if name == "face" and len(faces) > 1:
                emit(face_pair_cosine=round(cosine(*warm["vectors"][:2]), 4))
            if name == "clip":
                for precision in ("fp16", "bf16"):
                    test, elapsed = timed(infer, name, images, precision)
                    emit(
                        precision=precision,
                        seconds=elapsed,
                        cosine=compare(baseline, test),
                    )
            if name == opts.workers[-1] and opts.sustain:
                sustained(clips, frames, reference, opts.sustain)
            for i in range(opts.repeat):
                with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                    overlap = False
                    waiting = None
                    peak = 0
                    ram = available()
                    start = time.monotonic()
                    audio = pool.submit(timed, speech, clips)
                    vision = pool.submit(timed, infer, name, images)
                    while not (audio.done() and vision.done()):
                        active = sample()["handover"]["background_workers"]
                        if {name, "whisper"}.issubset(active):
                            overlap = True
                            if (
                                opts.interactive
                                and i == opts.repeat - 1
                                and name == opts.workers[-1]
                                and waiting is None
                            ):
                                waiting = pool.submit(timed, resume, model)
                        peak = max(
                            peak,
                            call("manager/telemetry")["hardware"]["vram_used_bytes"],
                        )
                        ram = min(ram, available())
                        time.sleep(0.04)
                    speech_out, a = audio.result()
                    visual, b = vision.result()
                    emit(
                        worker=name,
                        repeat=i,
                        overlap=overlap,
                        elapsed_s=round(time.monotonic() - start, 3),
                        speech_s=a,
                        infer_s=b,
                        agreement=compare(baseline, visual),
                        same_transcript=speech_out["digest"] == reference["digest"],
                        widths=speech_out["widths"],
                        peak_mib=peak // 2**20,
                        min_available_mib=ram,
                    )
                    if waiting:
                        emit(chat_wait_s=waiting.result()[1])
                    if (
                        not overlap
                        or device != "gpu"
                        or not compare(baseline, visual)
                        or speech_out["digest"] != reference["digest"]
                    ):
                        raise RuntimeError(f"{name} concurrent GPU check failed")
                    if (
                        opts.interactive
                        and i == opts.repeat - 1
                        and name == opts.workers[-1]
                        and not waiting
                    ):
                        raise RuntimeError("No chat handover observed")
    finally:
        state = sample()
        if state["handover"]["return_worker"] == "qwen4" and idle(state):
            emit(resume_s=timed(resume, model)[1])
        final = call("manager/workers")["workers"]
        emit(
            final=final["qwen4"]["state"],
            retained=[
                n for n, w in final.items() if n != "qwen4" and w["state"] == "ready"
            ],
        )
        if final["qwen4"]["state"] not in ("ready", "generating"):
            raise RuntimeError("Qwen4 has not returned to readiness")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels", type=Path, help="JSON array of expected OCR strings in frame order"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--face", type=Path, nargs="+", required=True)
    parser.add_argument("--frame", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--workers", nargs="+", choices=[*ROUTES, "minilm"], default=[*ROUTES, "minilm"]
    )
    parser.add_argument(
        "--widths", nargs="*", type=int, choices=[1, 2, 4, 8, 16], default=[4, 8, 16]
    )
    parser.add_argument("--repeat", type=int, choices=range(1, 11), default=2)
    parser.add_argument("--beams", action="store_true")
    parser.add_argument(
        "--sustain",
        type=int,
        choices=range(1, 31),
        help="Exercise warm CLIP and MiniLM throughout a speech batch",
    )
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument(
        "--run",
        action="store_true",
        required=True,
        help="Park idle Qwen4 temporarily for live qualification",
    )
    run(parser.parse_args())
