# Synthetic worker checks on the R9700

These are comparisons of execution modes on 17 December 2026. They do
not measure the change in whole-library indexing time. All inputs were
generated for this check. No application archives were indexed.

## Image workers

From the Iris media indexer run
`python benchmark_workers.py --mixed --sizes 8 --repeat 3 --precision fp32 fp16 bf16`
in its environment. Eight PNGs vary in width, text and colour. The serial
pass uses single-image requests. Batch timings include frame upload and
the response. Rates are images per second. For CLIP compare equal batch
sizes and drop the first pass of each precision for kernel warmup.

| Task | Reference | Measured |
| --- | --- | --- |
| CLIP | FP32 6.73–6.77 | FP16 65.33–81.56 after warmup, 14.12 on first batch |
| Paddle text detection | Serial 20.48 | Batched 37.68–39.88 |
| EasyOCR | Serial 9.22 | Batched 11.54–11.72 |
| Face detection | Serial 6.00 | Batched 8.18 on first batch, then 12.63–13.22 |

FP16 preserved all eight CLIP nearest neighbours. Minimum cosine agreement
with serial FP32 was 0.999991. BF16 reached 79–82 images per second with
minimum agreement 0.999605. The face inputs contain no people. Both paths
tested the same four orientations, exercising the fallback but leaving
positive detections and identity accuracy unmeasured.

## Text and speech

On the AI host, two runs of `benchmarks/bin/measure_minilm_cpu.py` measured
5.68–6.22 ms for one PyTorch query and 1.82–2.18 ms for ONNX FP32, excluding
the network and model load. The INT8 comparison reached a minimum cosine
of 0.953 for 64 texts. Only FP32 was exported for CPU serving.

For eight synthetic recordings, the Whisper batch request used 2,723,552
bytes with JSON/base64 and 2,042,890 with ASR1. The transcript matched.
Beam widths 1, 2 and 4 produced the same four segments for one test clip.
Retain beam 4 until tested against varied real speech with reference text.

## Chat and snapshots

Run `aimgr benchmark qwen4` or `aimgr benchmark qwen38` when the respective
model is loaded and idle. Comparing the first synthetic prompt with a
second sharing its prefix measures cache reuse. It cannot establish a
kernel speedup. On the installed Qwen3.8 release, time to first streamed
text was 2,272 ms then 1,231 ms.

The separate Qwen3.8 candidate passed local snapshot checks. On the desktop,
`llm/qwen3.8/tests/benchmark_snapshot_cpu_candidates.py` measured raw block
verification at 162 ms on the old path and 56–57 ms on the revised path.
This is an isolated CPU test. The deployed chat release still needs
qualification with the revised reader before promotion.
