"""Regression checks for the shared desktop monitor and the Pi file protocols."""

import io
import json
from unittest.mock import Mock

import pytest

from telemetry import pi_client


@pytest.fixture
def feed():
    return pi_client


HARDWARE = {
    "edge_millicelsius": 42000,
    "junction_millicelsius": 48000,
    "fan_percent": 35,
    "vram_used_bytes": 40,
    "vram_total_bytes": 100,
    "utilization_percent": 19,
}


def test_managed_feed_requires_the_local_tunnel_or_prior_binding(
    feed, monkeypatch, tmp_path
):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    state = tmp_path / "qwen-radiance-gpu-temperature" / "fixture"
    state.mkdir(parents=True)
    assert not feed.managed(state, "ai")
    (state / "aimgr-feed").touch()
    assert all(feed.managed(state, host) for host in ("ai", "lewis@ai"))
    assert not feed.managed(state, "other")
    assert not feed.managed(tmp_path, "ai")


def test_independent_hardware_and_cache_updates(feed):
    writes = []
    publish = feed.Publisher(lambda name, data: writes.append((name, data)))
    publish.accept({"schema": feed.SCHEMA, "hardware": dict(HARDWARE, ignored="extra")})
    assert len(writes) == 1
    name, sample = writes.pop()
    assert name == "sample.json" and sample["schema"].endswith(":v3")
    assert "ignored" not in sample and sample["fan_percent"] == 35
    cache = {k: {"version": k} for k in feed.FILES}
    cache.update(scheduler={"waiting": 0}, worker={"active": 0})
    publish.accept({"schema": feed.SCHEMA, "cache": cache})
    files = dict(writes)
    assert set(files) == {
        *feed.FILES.values(),
        "scheduler.json",
        "scheduler-v2.json",
        "telemetry-v1.json",
    }
    assert files["telemetry-v1.json"]["temperature"] == sample
    assert files["telemetry-v1.json"]["cache"] == cache["coverage"]
    assert files["scheduler-v2.json"]["backend"]["worker"] == cache["worker"]
    writes.clear()
    publish.accept({"schema": feed.SCHEMA, "hardware": HARDWARE})
    publish.accept(
        {"schema": feed.SCHEMA, "cache": {**cache, "phases": {"revision": 2}}}
    )
    assert [name for name, _ in writes] == [
        "sample.json",
        "request-phases.json",
        "telemetry-v1.json",
    ]
    publish.accept({"schema": feed.SCHEMA, "hardware": None, "cache": None})
    assert publish.hardware is None and publish.cache is None


def test_invalid_events_never_reach_the_footer(feed):
    publish = feed.Publisher(Mock())
    for event in (
        {"schema": "unexpected"},
        {"schema": feed.SCHEMA, "cache": {"scheduler": {}, "worker": 5}},
        *(
            {"schema": feed.SCHEMA, "hardware": {**HARDWARE, **bad}}
            for bad in (
                {"fan_percent": 200},
                {"vram_used_bytes": 101},
                {"vram_total_bytes": False},
            )
        ),
    ):
        with pytest.raises(ValueError):
            publish.accept(event)
    publish.write.assert_not_called()


def test_retry_after_tunnel_replacement(feed, monkeypatch, tmp_path):
    data = json.dumps({"schema": feed.SCHEMA, "hardware": HARDWARE}).encode() + b"\n"

    def response():
        stream = io.BytesIO(data)
        stream.status = 200
        stream.getheader = lambda *_args: "application/x-ndjson"
        return stream

    tunnel = Mock()
    tunnel.poll.side_effect = [1, None]
    conn = Mock()
    conn.getresponse.side_effect = response
    monkeypatch.setattr(feed.http.client, "HTTPConnection", lambda *_args, **_kw: conn)
    monkeypatch.setattr(feed.time, "sleep", lambda _: None)
    write = Mock()
    feed.follow(tmp_path, Mock(side_effect=[True, True, False]), write, tunnel_factory=lambda _: tunnel)
    assert conn.close.call_count == 2
    conn.request.assert_called_with("GET", "/v1/manager/telemetry/stream")
    assert [args[0] for args, _ in write.call_args_list] == [
        "aimgr-feed",
        "sample.json",
    ]
