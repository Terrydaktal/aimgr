"""Check qualification metrics and input handling without a GPU or live sessions."""

from pathlib import Path
import importlib.util
import json

import pytest


def load():
    script = Path(__file__).parents[1] / "benchmarks/bin/qualify_mixed.py"
    spec = importlib.util.spec_from_file_location("mixed_qual", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_speech_uses_the_reported_width_and_validates_identity(monkeypatch):
    mixed = load()
    clips = {bytes([n]): "one two" for n in range(16)}
    packet = mixed.speech_packet(clips)
    prefix, meta, raw = packet.split(b"\n", 2)
    assert prefix == b"ASR1" and raw == bytes(range(16))
    header = json.loads(meta)
    assert header["batch_size"] == 16
    results = {
        r["sha256"]: {"segments": [{"text": "ONE, two!"}]} for r in header["items"]
    }
    reply = {"results": results, "gpu_widths": [8, 8]}
    monkeypatch.setattr(mixed, "call", lambda *args: reply)
    out = mixed.speech(clips)
    assert out["widths"] == [8, 8] and out["wer"] == 0
    results.popitem()
    with pytest.raises(ValueError, match="Missing"):
        mixed.speech(clips)
    with pytest.raises(ValueError):
        mixed.speech_packet([b"duplicate"] * 2)
    assert mixed.errors("one two three", "one too") == (2, 3)


def test_bad_vectors_and_failed_image_calls_cannot_pass(monkeypatch):
    mixed = load()
    with pytest.raises(ValueError):
        mixed.compare({"vectors": [[1, 0]]}, {"vectors": [[0, 1]]})
    released = []

    def call(path, *args, **headers):
        if path == "images/upload":
            return {"lease": "owned"}
        if path == "images/release":
            released.append(headers["X-Frame-Lease"])
            return
        return {"items": [{"index": 0, "faces": []}]}

    monkeypatch.setattr(mixed, "call", call)
    with pytest.raises(ValueError, match="Positive face"):
        mixed.infer("face", [b"fixture"])
    assert released == ["owned"]


def test_simultaneous_calls_and_unknown_responses():
    mixed = load()
    state = {
        "handover": {"waiting_chat": 0},
        "workers": {"clip": {"active": 0, "queued": 0, "transition": None}},
    }
    assert mixed.idle(state)
    state["handover"]["waiting_chat"] = 1
    assert not mixed.idle(state)
    state["handover"]["waiting_chat"] = 0
    state["workers"]["clip"]["transition"] = "loading"
    assert not mixed.idle(state)
    assert mixed.timed(lambda *, quiet: quiet, quiet=True)[0]
