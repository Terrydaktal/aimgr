"""Offline checks in the worker environment. No weights or GPU needed."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from deployment.deploy import MODEL_SOURCES, model_source

for name, (_, relative) in MODEL_SOURCES.items():
    source = model_source(Path(__file__).resolve().parents[2], name, Path(relative).name)
    sys.path.insert(0, str(source.parent))

from unittest.mock import Mock

import numpy as np
import torch
from aiohttp import web
from easy import read_lines, tiled_craft
from minilm import text_batch
from paddle_text import reliable_regions


class BatchTest(unittest.TestCase):
    def test_adaptive(self):
        import io

        from PIL import Image
        from worker import FrameBatch

        blob = io.BytesIO()
        Image.new("RGB", (8, 8)).save(blob, "PNG")
        image = blob.getvalue()

        class Predict:
            def batch(self, images, precision):
                if len(images) > 1:
                    raise torch.OutOfMemoryError()
                return [{"ok": True}]

        runner = FrameBatch("clip", Predict(), False)
        data = (
            b'{"size":2}\n'
            + str([len(image), len(image), 1]).encode()
            + b"\n"
            + image * 2
            + b"x"
        )
        result = runner(data)
        self.assertEqual(result["batch_cap"], 1)
        self.assertEqual(sorted(row["index"] for row in result["items"]), [0, 1, 2])
        self.assertEqual(sum(row.get("ok", False) for row in result["items"]), 2)

    def test_text_dedupe(self):
        from minilm import cached

        encode = Mock(return_value=np.ones((2, 384), dtype=np.float32))
        run = cached(encode, "model")
        self.assertEqual(run(["a", "b", "a"], False)["cache_hits"], 1)
        self.assertEqual(run(["b", "a"], False)["cache_hits"], 2)
        encode.assert_called_once_with(["a", "b"])

    def test_bulk_tuning_survives_restart_and_ignores_stale_profiles(self):
        import tempfile
        from pathlib import Path
        from worker import BatchTuner

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.json"
            t = BatchTuner(path, "a")
            self.assertEqual(t.select("p", 8), 8)
            for width, cost in [(8, 11), (4, 7), (2, 13)]:
                for n in range(3):
                    t.observe("p", width, cost)
            self.assertEqual(BatchTuner(path, "a").select("p", 8), 4)
            self.assertEqual(BatchTuner(path, "b").select("p", 8), 8)
            path.write_text('{"revision":"a","rows":{"p":{"8":["x"]}}}')
            self.assertEqual(BatchTuner(path, "a").select("p", 8), 8)

    def test_binary_vectors_preserve_failed_frames(self):
        import json
        from worker import vector_response

        request = Mock(headers={"X-Aimgr-Vectors": "f32-v1"})
        response = vector_response(
            request,
            {
                "items": [
                    {"index": 2, "error": "bad"},
                    {"index": 0, "embedding": [1.0] * 1024},
                ]
            },
        )
        version, meta, payload = response.body.split(b"\n", 2)
        self.assertEqual(version, b"F32V1")
        self.assertEqual(json.loads(meta)["matrix"], [1, 1024])
        self.assertEqual(len(payload), 4096)
        self.assertEqual(json.loads(meta)["items"][0]["index"], 2)

    def test_validate_before_running_model(self):
        self.assertEqual(text_batch(b'{"texts":["one","two"]}'), ["one", "two"])
        for data in (
            b"{}",
            b"invalid",
            b'{"texts":[]}',
            b'{"texts":[false]}',
            b'{"texts":[" "]}',
            b'{"texts":[' + b'"x",' * 128 + b'"y"]}',
        ):
            with self.assertRaises(web.HTTPBadRequest):
                text_batch(data)


class RegionsTest(unittest.TestCase):
    box = ((10, 10), (80, 10), (80, 30), (10, 30))

    def test_coverage(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        image[15:25, 15:60] = 255
        self.assertTrue(reliable_regions(image, [self.box], [0.95]))
        for scores in ([], None, [0.5], [float("nan")]):
            self.assertFalse(reliable_regions(image, [self.box], scores))
        self.assertFalse(reliable_regions(image, [self.box] * 256, [1] * 256))
        image[60:70, 20:50] = 255
        self.assertFalse(reliable_regions(image, [self.box], [0.95]))

    def test_fallback(self):
        reader = Mock()
        good = [(self.box, "text", 0.95)]
        reader.recognize.return_value = good
        self.assertEqual(read_lines(reader, None, [self.box], 8), (good, True))
        reader.readtext.assert_not_called()
        reader.readtext.return_value = good
        for result in ([], [(self.box, "", 1)], [(self.box, "?", 0.1)]):
            reader.recognize.return_value = result
            self.assertEqual(read_lines(reader, None, [self.box], 8), (good, False))
        reader.recognize.side_effect = ValueError
        self.assertEqual(read_lines(reader, None, [self.box], 8), (good, False))
        self.assertEqual(reader.readtext.call_count, 4)


class CraftTilesTest(unittest.TestCase):
    def test_score_map_stitching(self):
        # Encode source coordinates in both score channels so gaps, overlaps
        # or a half-resolution offset show up even on the last partial tile.
        def detector(x):
            self.assertLessEqual(max(x.shape[-2:]), 768)
            self.assertEqual(tuple(n % 128 for n in x.shape[-2:]), (0, 0))
            return x[:, :2, ::2, ::2].permute(0, 2, 3, 1), None

        detect = tiled_craft(detector)
        for height, width in [
            (96, 544),
            (96, 768),
            (800, 64),
            (128, 2560),
            (1504, 1632),
        ]:
            with self.subTest(height=height, width=width):
                x = torch.arange(2 * height * width, dtype=torch.float32).reshape(
                    1, 2, height, width
                )
                scores, _ = detect(x)
                self.assertTrue(
                    torch.equal(scores, x[:, :, ::2, ::2].permute(0, 2, 3, 1))
                )


class OptimisationTests(unittest.TestCase):
    def test_recover_after_oom(self):
        import json
        import struct

        from worker import FrameBatch

        rgb = b"RGB1" + struct.pack(">II", 2, 2) + bytes(12)
        body = b'{"size":2}\n' + json.dumps([len(rgb)] * 2).encode() + b"\n" + rgb * 2
        pred = Mock()
        pred.batch.side_effect = lambda images, precision: [{} for _ in images]
        batch = FrameBatch("clip", pred, False)
        batch.cap = 1
        for _ in range(8):
            result = batch(body)
        self.assertEqual(result["batch_cap"], 2)
        self.assertEqual([r["index"] for r in result["items"]], [0, 1])

    def test_tuning_can_recover_after_oom(self):
        import struct

        from worker import FrameBatch

        rgb = b"RGB1" + struct.pack(">II", 2, 2) + bytes(12)
        body = b'{"size":4,"tune":true}\n[24,24,24,24]\n' + rgb * 4
        pred = Mock()
        pred.batch.side_effect = lambda images, precision: [{} for _ in images]
        batch = FrameBatch("clip", pred, False)
        batch.tuner = Mock()
        batch.tuner.select.side_effect = lambda key, maximum: maximum
        batch.cap = 1
        for _ in range(8):
            result = batch(body)
        self.assertEqual(result["batch_cap"], 2)
        self.assertEqual(batch(body)["batch_widths"], [2, 2])

    def test_batched_rotations(self):
        from buffalo import batch_rotations
        from PIL import Image

        predictor = Mock()
        predictor.batch.side_effect = [
            [{"faces": [{"confidence": 0.9}]}, {"faces": []}]
        ] + [[{"faces": [{"confidence": 0.7}]}] for _ in range(3)]
        results = batch_rotations(
            predictor, [Image.new("RGB", (2, 2)) for _ in range(2)], 0.8
        )
        self.assertEqual([len(r["faces"]) for r in results], [1, 3])
        self.assertTrue(all(r["rotated"] for r in results[1]["faces"]))


if __name__ == "__main__":
    unittest.main()
