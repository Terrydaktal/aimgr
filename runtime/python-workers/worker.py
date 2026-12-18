"""Offline inference. Accept image bytes or a bounded MiniLM batch, never paths."""

import argparse
import asyncio
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from aiohttp import web
from PIL import Image, ImageOps
from worker_progress import progress


def load_model(name, device, spec):
    # A deployed service carries only its own model module.
    from importlib import import_module

    module = import_module(spec["module"])
    return getattr(module, name)(device, spec)


def configure_device(selected, budget, pci):
    if selected == "cpu":
        return torch.device("cpu")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("GPU requested but ROCm is unavailable")
    # PyTorch exposes HIP through the cuda API. Match the R9700 used by Coherence.
    identity = tuple(int(part, 16) for part in pci.split(".")[0].split(":"))
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        if (props.pci_domain_id, props.pci_bus_id, props.pci_device_id) == identity:
            torch.cuda.set_device(index)
            torch.cuda.set_per_process_memory_fraction(
                min(1.0, budget * 2**20 / props.total_memory), index
            )
            return torch.device("cuda", index)
    raise RuntimeError(f"GPU at {pci} is unavailable")


def unpack_frames(body):
    try:
        options, lengths, raw = body.split(b"\n", 2)
        opts, sizes = json.loads(options), json.loads(lengths)
        if (
            not isinstance(opts, dict)
            or not isinstance(sizes, list)
            or not 1 <= len(sizes) <= 32
            or not all(type(n) is int and n > 0 for n in sizes)
            or sum(sizes) != len(raw)
        ):
            raise ValueError
        indices = opts.get("indices", list(range(len(sizes))))
        if (
            not isinstance(indices, list)
            or not indices
            or not all(type(i) is int and 0 <= i < len(sizes) for i in indices)
            or len(set(indices)) != len(indices)
        ):
            raise ValueError
        offsets = [0]
        for size in sizes:
            offsets.append(offsets[-1] + size)
        return opts, [(i, raw[offsets[i] : offsets[i + 1]]) for i in indices]
    except (ValueError, TypeError, RecursionError) as exc:
        raise web.HTTPBadRequest(text="Invalid frame packet") from exc


def decoded(data, side):
    if data.startswith(b"RGB1"):
        import struct

        if len(data) < 12:
            raise ValueError
        w, h = struct.unpack(">II", data[4:12])
        if not w or not h or w * h > 16000000 or len(data) != 12 + 3 * w * h:
            raise ValueError
        img = Image.frombytes("RGB", (w, h), data[12:])
    else:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as src:
            if src.width * src.height > 16000000:
                raise ValueError
            img = ImageOps.exif_transpose(src).convert("RGB")
    if max(img.size) > side:
        import cv2

        scale = side / max(img.size)
        size = tuple(max(1, round(n * scale)) for n in img.size)
        img = Image.fromarray(
            cv2.resize(np.asarray(img), size, interpolation=cv2.INTER_AREA)
        )
    return img


def vector_response(request, data, **kwargs):
    """Negotiated little-endian matrix, retaining metadata and per-image errors."""
    if request.headers.get("X-Aimgr-Vectors") == "f32-v1":
        if "embeddings" in data:
            vectors = data.pop("embeddings")
        else:
            vectors = [
                row.pop("embedding") for row in data["items"] if "embedding" in row
            ]
        matrix = np.asarray(vectors, dtype="<f4")
        data["matrix"] = list(matrix.shape) if vectors else [0, 1024]
        return web.Response(
            body=b"F32V1\n" + json.dumps(data).encode() + b"\n" + matrix.tobytes(),
            content_type="application/octet-stream",
            **kwargs,
        )
    return web.json_response(data, **kwargs)


def prepared(frames, side):
    """Bound lookahead to one decoded frame during GPU inference."""
    from concurrent.futures import ThreadPoolExecutor

    def read(pair):
        i, encoded = pair
        start = time.monotonic()
        try:
            img = decoded(encoded, side)
        except (OSError, ValueError, Image.DecompressionBombError):
            img = None
        return i, img, time.monotonic() - start

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(read, frames[0])
        for pair in frames[1:]:
            prev = pending.result()
            pending = pool.submit(read, pair)
            yield prev
        yield pending.result()


class BatchTuner:
    """Explore bounded widths on useful work. No input or embedding is stored."""

    def __init__(self, path, revision):
        self.path, self.revision = path, revision
        self.samples = {}
        try:
            doc = json.loads(path.read_text())
            if doc["revision"] == revision and isinstance(doc["rows"], dict):
                rows = doc["rows"]
                if len(rows) <= 128 and all(
                    isinstance(r, dict)
                    and len(r) <= 32
                    and all(
                        isinstance(values, list)
                        and len(values) <= 9
                        and all(
                            type(v) in (float, int) and 0 <= v < 1e9 for v in values
                        )
                        for values in r.values()
                    )
                    for r in rows.values()
                ):
                    self.samples = rows
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def select(self, key, maximum):
        import statistics

        widths = sorted({min(maximum, w) for w in (2, 4, 8, 16, 32)}, reverse=True)
        rows = self.samples.get(key, {})
        for w in widths:
            if len(rows.get(str(w), [])) < 3:
                return w
        return min(widths, key=lambda w: statistics.median(rows[str(w)]))

    def observe(self, key, width, ms):
        row = self.samples.setdefault(key, {}).setdefault(str(width), [])
        row.append(round(ms, 3))
        del row[:-9]
        if len(self.samples) > 128:
            self.samples.pop(next(iter(self.samples)))
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(revision=self.revision, rows=self.samples)))
            tmp.replace(self.path)
        except OSError:
            pass


class FrameBatch:
    """Bound decoded pixels separately from wire bytes. Keep output slots stable."""

    def __init__(self, name, predict, gpu):
        self.name, self.predict, self.gpu = name, predict, gpu
        self.cap = 32
        self.reductions = self.stable = 0
        self.limits = {}
        self.tuner = None
        self.widths = []

    def evaluate(self, group, opts, size):
        if self.name in ("clip", "paddle"):
            return self.predict.batch(
                [image for _, image in group], opts.get("precision", "fp32")
            )
        if self.name == "face":
            from buffalo import batch_rotations

            return batch_rotations(
                self.predict, [im for _, im in group], opts.get("threshold", 0.5)
            )
        if self.name == "ocr" and hasattr(self.predict, "batch"):
            return self.predict.batch(
                [img for _, img in group],
                [opts.get("regions", {}).get(str(i)) for i, _ in group],
                size,
            )
        return [
            self.predict(img, False, opts.get("regions", {}).get(str(i)), size)
            for i, img in group
        ]

    def run_group(self, group, opts, size):
        try:
            output = self.evaluate(group, opts, size)
            if len(output) != len(group):
                raise RuntimeError("Incomplete batch")
            self.widths.append(len(group))
            return [dict(row, index=i) for (i, _), row in zip(group, output)]
        except torch.OutOfMemoryError:
            if size == 1:
                raise
            size = max(1, min(size, len(group)) // 2)
            self.stable = 0
            self.cap = min(self.cap, size)
            self.reductions += 1
        except (ValueError, OSError, RuntimeError) as exc:
            if len(group) == 1:
                return [{"index": group[0][0], "error": type(exc).__name__}]
            size = max(1, len(group) // 2)
        if self.gpu:
            torch.cuda.empty_cache()
        return [
            row
            for start in range(0, len(group), size)
            for row in self.run_group(group[start : start + size], opts, size)
        ]

    @torch.inference_mode()
    def __call__(self, data):
        start = time.monotonic()
        before = self.reductions
        opts, frames = unpack_frames(data)
        side = opts.get("side", 2048)
        size = opts.get("size", 4)
        precision = opts.get("precision", "fp32")
        if precision == "auto":
            precision = opts["precision"] = (
                "fp16" if self.gpu and self.name == "clip" else "fp32"
            )
        threshold = opts.get("threshold", 0.5)
        regions = opts.get("regions", {})
        if not isinstance(regions, dict):
            raise web.HTTPBadRequest()
        for boxes in regions.values():
            if not isinstance(boxes, list) or len(boxes) > 256:
                raise web.HTTPBadRequest()
            for points in boxes:
                coords = np.asarray(points, dtype=object)
                if coords.shape != (4, 2) or not all(
                    type(v) in (int, float) and 0 <= v <= 4096 for v in coords.flat
                ):
                    raise web.HTTPBadRequest()
        if (
            type(size) is not int
            or not 1 <= size <= 32
            or type(side) is not int
            or not 128 <= side <= 4096
            or type(threshold) not in (float, int)
            or not 0 <= threshold <= 1
            or precision not in ("fp32", "fp16", "bf16")
            or (precision != "fp32" and (not self.gpu or self.name != "clip"))
        ):
            raise web.HTTPBadRequest(text="Invalid or unsupported inference options")
        result, group = [], []
        pixels = 0
        self.cap, self.stable = self.limits.get(
            precision, (32, 0) if self.limits else (self.cap, self.stable)
        )
        requested_size = size
        tuning = self.tuner and opts.get("tune") is True and len(frames) >= 4
        if tuning:
            maximum = min(self.cap, size, len(frames))
            key = f"{precision}-{(side + 255) // 256}-{len(frames)}-{size}"
            size = self.tuner.select(key, maximum)
        self.widths = []
        decode_s = 0
        for i, image, cost in prepared(frames, side):
            decode_s += cost
            if image is None:
                result.append({"index": i, "error": "invalid_image"})
                continue
            area = image.width * image.height
            if group and (
                len(group) >= min(size, self.cap) or pixels + area > 16000000
            ):
                result.extend(self.run_group(group, opts, min(size, self.cap)))
                pixels, group = 0, []
            group.append((i, image))
            pixels += area
        if group:
            result.extend(self.run_group(group, opts, min(size, self.cap)))
        if (
            requested_size > self.cap
            and len(frames) > self.cap
            and max(self.widths, default=0) == self.cap
            and before == self.reductions
            and all("error" not in item for item in result)
        ):
            self.stable += 1
            if self.stable >= 8:
                self.cap = min(32, self.cap + max(1, self.cap // 4))
                self.stable = 0
        if (
            tuning
            and before == self.reductions
            and max(self.widths, default=0) == size
            and all("error" not in r for r in result)
        ):
            self.tuner.observe(
                key, size, (time.monotonic() - start) * 1000 / len(frames)
            )
        self.limits[precision] = (self.cap, self.stable)
        return {
            "batch_widths": self.widths,
            "decode_ms": round(decode_s * 1000, 2),
            "items": result,
            "precision": precision,
            "batch_cap": self.cap,
            "oom_reductions": self.reductions,
            "elapsed_ms": round((time.monotonic() - start) * 1000, 2),
        }


def main(name, selected, settings):
    if name in ("ocr", "paddle", "face") and selected == "gpu":
        # Before the first HIP call: avoid exhaustive searches for every
        # new image, word width and number of text boxes.
        os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
    spec = json.loads(settings.read_text())[name]
    progress(f"Initialising {selected.upper()} runtime")
    device = configure_device(selected, spec["budget_mib"], spec["gpu_pci"])
    if selected == "gpu":
        progress("Initialising GPU kernels")
        torch.zeros(1, device=device).add_(1)
        torch.cuda.synchronize(device)
    progress("Loading model libraries and weights")
    predict = load_model(name, device, spec)
    batch = FrameBatch(name, predict, selected == "gpu")
    progress("Warming up inference")
    with torch.inference_mode():
        if name == "minilm":
            predict(["warmup"], False)
        else:
            predict(Image.new("RGB", (256, 256)), False)
    progress("Starting inference listener")
    from hashlib import sha256

    from worker_progress import timings

    lock = asyncio.Lock()
    identity = {
        "model": spec["model"],
        "device": selected,
        "rgb_packet": True,
        "engine_version": str(torch.__version__),
        "build": settings.resolve().parent.name,
        "config_fingerprint": sha256(settings.read_bytes()).hexdigest(),
        "model_revision": sha256(
            json.dumps(
                sorted(
                    (f.name, f.stat().st_size, f.stat().st_mtime_ns)
                    for f in Path(spec["model_dir"]).iterdir()
                    if f.is_file()
                )
            ).encode()
        ).hexdigest()[:16],
        "loading_ms": timings,
        "runtime": "rocm" if selected == "gpu" else "cpu",
    }
    if selected == "gpu":
        identity.update(
            architecture=torch.cuda.get_device_properties(device).gcnArchName,
            hip=torch.version.hip,
        )

    batch.tuner = BatchTuner(
        Path.home() / ".local/state/aimgr" / f"batches-{name}-{selected}.json",
        [
            identity["build"],
            identity["model_revision"],
            str(torch.__version__),
            identity.get("architecture"),
        ],
    )

    @torch.inference_mode()
    def run(data, embeddings):
        if name == "minilm":
            from minilm import text_batch

            texts = text_batch(data)
            precision = json.loads(data).get("precision", "fp32")
            if precision not in ("fp16", "fp32") or (
                precision == "fp16" and not hasattr(predict, "fp16")
            ):
                raise web.HTTPBadRequest(text="Unsupported text precision")
            fn = predict.fp16 if precision == "fp16" else predict
            return {
                "model": spec["model"],
                "device": selected,
                "precision": precision,
                **fn(texts, False),
            }
        try:
            with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as image:
                if image.width * image.height > 16000000:
                    raise ValueError
                rgb = ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise web.HTTPBadRequest(
                text="Expected JPEG, PNG or WebP up to 16 megapixels"
            ) from exc
        return {"model": spec["model"], **predict(rgb, embeddings)}

    async def infer(request):
        async with lock:
            try:
                data = await request.read()
                if request.path.endswith("/batch"):
                    before = batch.reductions
                    report = await asyncio.to_thread(batch, data)
                    response = (
                        (lambda data, **kw: vector_response(request, data, **kw))
                        if name == "clip"
                        else web.json_response
                    )
                    return response(
                        dict(report, model=spec["model"], device=selected),
                        headers={
                            "X-Worker-Oom": str(int(batch.reductions > before)),
                            "X-Worker-Decode-Ms": str(round(report["decode_ms"])),
                            "X-Worker-Width": str(
                                max(report["batch_widths"], default=0)
                            ),
                            "X-Worker-Frames": str(len(report["items"])),
                            "X-Worker-Inference-Ms": str(round(report["elapsed_ms"])),
                            "X-Worker-Oom-Reductions": str(batch.reductions),
                        },
                    )
                start = time.monotonic()
                result = await asyncio.to_thread(
                    run, data, request.query.get("embeddings") == "1"
                )
                if name == "minilm":
                    return vector_response(
                        request,
                        result,
                        headers={
                            "X-Worker-Inference-Ms": str(
                                round((time.monotonic() - start) * 1000)
                            ),
                            "X-Worker-Cache-Hits": str(result["cache_hits"]),
                        },
                    )
                return web.json_response(result)
            except torch.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                raise web.HTTPServiceUnavailable(
                    headers={"X-Worker-Oom": "1"},
                    text="Python worker GPU memory budget exhausted",
                ) from exc

    async def health(request):
        result = {**identity, "busy": lock.locked()}
        if selected == "gpu":
            result.update(
                allocated_bytes=torch.cuda.memory_allocated(device),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            )
        return web.json_response(result)

    app = web.Application(client_max_size=16 * 1024 * 1024)
    app.router.add_get("/health", health)
    app.router.add_post("/infer", infer)
    if name != "minilm":
        app.router.add_post("/infer/batch", infer)
    web.run_app(app, host="127.0.0.1", port=spec["port"], access_log=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--device", choices=["cpu", "gpu"], required=True)
    parser.add_argument(
        "--settings",
        type=Path,
        default=Path(__file__).with_name("worker-settings.json"),
    )
    options = parser.parse_args()
    main(options.name, options.device, options.settings)
