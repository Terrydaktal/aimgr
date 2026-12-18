# HTTP server source for image and text workers

Each process loads one model. [worker.py](worker.py) handles device setup, request decoding, batching, health and HTTP responses. [worker_progress.py](worker_progress.py) reports startup stages.

| Worker | Source | Input and result |
| --- | --- | --- |
| clip | `image-inference/clip/siglip.py` | Images to embeddings |
| face | `image-inference/face/buffalo.py` | Images to face locations and optional embeddings |
| paddle | `image-inference/ocr/paddleocr/paddle_text.py` | Images to candidate text regions |
| ocr | `image-inference/ocr/easyocr/easy.py` | Images and optional regions to recognised text |
| minilm | `text-inference/minilm/minilm.py` | Text to embeddings |

1. Edit the model implementation in its own directory. The release builder restricts each worker to its declared module in [sources.json](sources.json) and its approved location in [deploy.py](../../deployment/deploy.py).
2. Manage dependencies in the model directory using its own `pyproject.toml` and `uv.lock`. Run `uv lock --check` in that directory.
3. From aimgr with the two model checkouts available, run `uv run --python 3.12 --with torch --with numpy --with opencv-python-headless python -m unittest discover -s runtime/python-workers -p test_worker.py`. These tests use synthetic inputs.
4. From the aimgr checkout run `python3 deploy.py --worker NAME` using a worker ID from the table. The deployer packages the two common modules, the selected model module and its generated `worker-settings.json`. The service pins its own locked environment. Once a previous version exists, `python3 deploy.py --rollback-worker NAME` restores that pair. Both operations require an unloaded worker.

The manager owns service selection, resource allocation and configuration. Each worker starts with its name and `--device cpu` or `--device gpu`, reads its packaged settings and reports health on loopback. For a source run, pass `--settings` with the path to the generated settings.

## Batch execution

The manager can reuse an EXIF-corrected RGB packet within a frame lease.
Large packets retain the encoded path. Each worker applies its own resize.
Face detection and recognition batch inputs separately. The detector rearranges
the exported spatial heads to keep anchors from different frames separate.
A GPU memory failure reduces the worker's batch cap. After eight successful
requests large enough to exercise the cap the worker tries a larger batch.

PaddleOCR keeps PaddleX preprocessing and polygon extraction. On ROCm the
worker translates the pinned mobile detector graph into PyTorch operations.
An unrecognised graph fails the GPU load. The CPU path uses Paddle's native
predictor. Run `aimgr benchmark paddle` to compare warm synthetic batches.

## Choosing a batch size

For bulk image work, `tune: true` lets the worker try several widths within
the request and memory limits. It takes three samples per width, then chooses
the lowest median time per image. A single frame can be decoded ahead of
inference. OOM recovery applies independently to each precision.

The worker keeps up to nine timings per width for up to 128 combinations
of precision, image size range, frame count and requested width. It saves
these in `~/.local/state/aimgr/batches-{worker}-{device}.json`. A change
to the build, model or execution environment invalidates the measurements.
No frames or vectors are written to these files.

## MiniLM CPU inference

Run `benchmarks/bin/measure_minilm_cpu.py MODEL_DIRECTORY --export` with
the text environment and ONNX export dependencies on the model host.
It compares local PyTorch, ONNX FP32 and INT8 outputs and writes the FP32
graph beside the weights, keyed by the SHA-256 of `model.safetensors`.
Use the same model directory for the worker. Without a matching graph the
CPU worker can use PyTorch. Repeated text lookups use a bounded in-memory
cache local to the worker process.
