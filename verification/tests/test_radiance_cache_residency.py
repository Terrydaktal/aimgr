from __future__ import annotations

import json

import pytest

from qwen_r9700_lab import radiance_cache_residency as residency_module
from qwen_r9700_lab.radiance_cache_residency import (
    ResidencyProbe,
    RoundAcceptance,
    legacy_sample,
    public_request_phases,
    public_worker_status,
    restore_last_round_acceptance,
)

ABI, CHAT, GEN, OTHER = "a" * 64, "b" * 64, "c" * 64, "d" * 64


def backend_metadata(root, abi=ABI):
    config = {
        "kv_connector": "OffloadingConnector",
        "kv_connector_extra_config": {
            "secondary_tiers": [
                {"type": "qwen_chat_fs", "root_dir": f"/cache/snapshots/{abi}/data"}
            ]
        },
    }
    return {
        "running": True,
        "mounts": [{"Destination": "/cache", "Source": str(root)}],
        "args": ["--kv-transfer-config", json.dumps(config)],
    }


def test_live_namespace_uses_the_backend_cache_mount_and_not_client_environment(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("QWEN_RADIANCE_CACHE_ABI", "7" * 64)
    metadata = backend_metadata(tmp_path)
    assert residency_module.backend_namespace(metadata, tmp_path) == ABI
    for invalid in (
        {**metadata, "running": False},
        {**metadata, "mounts": [{"Destination": "/cache", "Source": "/wrong-cache"}]},
        {**metadata, "args": metadata["args"] * 2},
        backend_metadata(tmp_path, "../old"),
    ):
        with pytest.raises(ValueError):
            residency_module.backend_namespace(invalid, tmp_path)


def test_namespace_discovery_is_shared_cached_and_invalidated_on_backend_replacement(
    tmp_path, monkeypatch
):
    clock = [0]
    report = {"instance_id": "1" * 32}
    inspected = []

    def inspect(root):
        assert root == tmp_path
        inspected.append(report["instance_id"])
        if report["instance_id"] == "3" * 32:
            raise ValueError("backend metadata unavailable")
        return ABI if report["instance_id"] == "1" * 32 else OTHER

    monkeypatch.setattr(residency_module, "optional_json", lambda _: report)
    monkeypatch.setattr(residency_module, "inspect_backend_namespace", inspect)
    monkeypatch.setattr(residency_module.time, "monotonic", lambda: clock[0])
    namespace = residency_module.LiveCacheNamespace(tmp_path)
    for _ in range(100):
        assert namespace.read() == ABI
    assert inspected == ["1" * 32]
    report["instance_id"] = "2" * 32
    assert namespace.read() == OTHER
    assert inspected == ["1" * 32, "2" * 32]
    report["instance_id"] = "3" * 32
    assert namespace.read() is None  # Never carry a predecessor's ABI into the new instance.
    assert namespace.read() is None
    assert len(inspected) == 3
    clock[0] = 10
    assert namespace.read() is None
    assert len(inspected) == 4


def fixture(tmp_path):
    probe = ResidencyProbe(tmp_path, ABI)
    directory = probe.managed / CHAT
    generation = directory / "generations" / GEN
    generation.mkdir(parents=True)
    block = generation / ("g0-" + "1" * 64 + ".qkv")
    block.write_bytes(b"synthetic opaque KV payload")
    details = block.stat()
    metadata = {
        "id": CHAT,
        "generation": GEN,
        "tokens": 40_000,
        "head": [block.name],
        "title": "private fixture title must not leave the probe",
        "verified_head": {
            block.name: [details.st_ino, details.st_size, details.st_mtime_ns, details.st_ctime_ns]
        },
    }
    (directory / "chat.json").write_text(json.dumps(metadata))
    chat = {"chat_id": CHAT, "generation": GEN}
    scheduler = {"pid": 123, "updated_at": 100, "switches": 3, "requests": []}
    worker = {
        "pid": 123,
        "switches": 3,
        "last_handover": "swap",
        "residency": {"active": chat, "images": []},
    }
    tail = {"pid": 123, "updated_at": 100, "chats": [{**chat, "tokens": 47_000}]}
    return probe, scheduler, worker, tail, block


def test_purged_marker_is_absent_and_same_chat_can_be_reactivated(tmp_path):
    probe, _, _, _, block = fixture(tmp_path)
    metadata_path = block.parent.parent.parent / "chat.json"
    metadata = json.loads(metadata_path.read_text())
    assert probe.disk_heads() == ({(CHAT, GEN): 40_000}, True)
    block.unlink()
    marker = {**metadata, "generation": OTHER, "status": "purged", "tokens": 0, "head": []}
    metadata_path.write_text(json.dumps(marker))
    assert probe.disk_heads() == ({}, True)
    assert probe.disk_heads() == ({}, True)  # Cached manifest also remains excluded.

    # A genuine empty chat is distinct from a deletion marker, and reusing the
    # same ID with a new generation must make it visible again.
    metadata_path.write_text(json.dumps({**marker, "status": "active", "generation": ABI}))
    assert probe.disk_heads() == ({(CHAT, ABI): 0}, True)
    revived_block = block.parent.parent / ABI / block.name
    revived_block.parent.mkdir()
    revived_block.write_bytes(b"reactivated synthetic KV payload")
    details = revived_block.stat()
    metadata_path.write_text(json.dumps({
        **metadata, "status": "active", "generation": ABI,
        "verified_head": {block.name: [
            details.st_ino, details.st_size, details.st_mtime_ns, details.st_ctime_ns,
        ]},
    }))
    assert probe.disk_heads() == ({(CHAT, ABI): 40_000}, True)


@pytest.mark.parametrize("field,value", [("tokens", 1), ("head", ["g0-" + "1" * 64 + ".qkv"])])
def test_malformed_purge_marker_remains_an_unknown_head(tmp_path, field, value):
    probe, _, _, _, block = fixture(tmp_path)
    path = block.parent.parent.parent / "chat.json"
    metadata = {"id": CHAT, "generation": GEN, "status": "purged", "tokens": 0, "head": []}
    metadata[field] = value
    path.write_text(json.dumps(metadata))
    assert probe.disk_heads() == ({(CHAT, GEN): None}, True)


@pytest.mark.parametrize(("detailed", "preview"), [(False, False), (True, False), (True, True)])
def test_shared_feed_refreshes_memory_every_half_second_and_verifies_disk_once_a_second(
    tmp_path, monkeypatch, capsys, detailed, preview
):
    probe, scheduler, worker, tail, _ = fixture(tmp_path)
    request = {
        "chat_id": CHAT,
        "generation": GEN,
        "state": "running",
        "computed_tokens": 47_000,
        "input_tokens": 50_000,
    }
    scheduler["requests"] = [request]
    clock = [0.0]
    disk_checks = []

    def disk_heads():
        disk_checks.append(clock[0])
        return {(CHAT, GEN): 40_000 if clock[0] < 1 else 45_000}, True

    class FinishedError(Exception):
        pass

    def sleep(seconds):
        assert seconds == 0.5
        clock[0] += seconds
        request["computed_tokens"] += 1000
        if clock[0] > 1:
            raise FinishedError

    sources = {
        "/dev/shm/qwen-radiance-fair-public-phases.json": None,
        "/dev/shm/qwen-radiance-fair-public-stops-status.json": None,
        "/dev/shm/qwen-radiance-fair-public-scheduler.json": scheduler,
        "/dev/shm/qwen-radiance-fair-public-worker.json": worker,
        "/dev/shm/qwen-radiance-snapshot-tail.json": tail,
    }
    completion_reads = []

    def read_status(path):
        if path.endswith("-stops-status.json"):
            completion_reads.append(clock[0])
        return sources[path]

    monkeypatch.setattr(probe, "disk_heads", disk_heads)
    monkeypatch.setattr(residency_module, "ResidencyProbe", lambda *_: probe)
    monkeypatch.setattr(residency_module, "optional_json", read_status)
    monkeypatch.setattr(residency_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(residency_module.time, "time", lambda: 100 + clock[0])
    monkeypatch.setattr(residency_module.time, "sleep", sleep)
    monkeypatch.setattr(
        residency_module,
        "StatusChanges",
        lambda: type("Changes", (), {"wait": staticmethod(sleep)})(),
    )
    argv = ["probe", "0.5", str(tmp_path), ABI]
    if detailed:
        argv.append("--detailed-phases")
    if preview:
        argv.append("--reuse-preview")
    monkeypatch.setattr(residency_module.sys, "argv", argv)
    with pytest.raises(FinishedError):
        residency_module.main()
    lines = capsys.readouterr().out.splitlines()
    assert all(len(line.split("\t")) == (7 if preview else 6 if detailed else 5) for line in lines)
    samples = [json.loads(line.split("\t")[3]) for line in lines]
    assert all(value["schema"] == "urn:qwen-r9700:cache-residency:v2" and "reuse_revision" not in value
               for value in samples)
    if preview:
        revisions = [json.loads(line.split("\t")[6]) for line in lines]
        assert all(value["schema"] == "urn:qwen-r9700:cache-residency:v3" and "reuse_revision" in value
                   for value in revisions)
    assert [value["observed_at_ms"] for value in samples] == [100000, 100500, 101000]
    assert [value["chats"][0]["gpu_tokens"] for value in samples] == [47000, 48000, 49000]
    assert [value["chats"][0]["disk_saved_tokens"] for value in samples] == [40000, 40000, 45000]
    assert disk_checks == [0, 1]
    assert completion_reads == [0, 1]


def test_gpu_ram_disk_and_live_progress_are_generation_scoped(tmp_path):
    probe, scheduler, worker, tail, _ = fixture(tmp_path)
    first = probe.sample(scheduler, worker, tail, now=100)
    assert first["live"] and first["complete"]
    assert first["chats"][0] == {
        "chat_id": CHAT,
        "generation": GEN,
        "gpu_tokens": 47_000,
        "ram_tokens": 0,
        "disk_tokens": 47_000,
        "disk_saved_tokens": 40_000,
        "input_tokens": None,
        "reuse_revision": None,
    }
    assert "private fixture" not in json.dumps(first)
    scheduler["requests"] = [
        {
            "chat_id": CHAT,
            "generation": GEN,
            "state": "running",
            "computed_tokens": 48_532,
            "input_tokens": 48_000,
        }
    ]
    assert probe.sample(scheduler, worker, tail, now=101)["chats"][0]["gpu_tokens"] == 48_532
    scheduler["requests"] = []
    assert probe.sample(scheduler, worker, tail, now=102)["chats"][0]["gpu_tokens"] == 48_532
    worker["residency"] = {
        "active": {"chat_id": OTHER, "generation": GEN},
        "images": [{"chat_id": CHAT, "generation": GEN}],
    }
    row = probe.sample(scheduler, worker, tail, now=102)["chats"][0]
    assert row["gpu_tokens"] == 0 and row["ram_tokens"] == 48_532
    worker["residency"]["images"] = []
    row = probe.sample(scheduler, worker, tail, now=102)["chats"][0]
    assert row["gpu_tokens"] == row["ram_tokens"] == 0
    assert row["disk_tokens"] == 47_000  # RAM tail still assists the disk restore.


def test_completed_context_survives_idle_without_a_local_vm_transcript(tmp_path):
    from qwen_r9700_lab.radiance_cache_live import build_rows

    probe, scheduler, worker, tail, _ = fixture(tmp_path)
    request = {"chat_id": CHAT, "generation": GEN, "state": "running",
               "computed_tokens": 48_532, "input_tokens": 48_000}
    scheduler["requests"] = [request]
    probe.sample(scheduler, worker, tail, now=100)
    scheduler["requests"] = []
    completed = {"schema": "urn:qwen-r9700:request-stops-status:v1", "pid": 123,
                 "recent": [{"chat_id": CHAT, "generation": GEN, "input_tokens": 48_000,
                             "output_tokens": 533, "total_tokens": 48_533}]}
    cache = probe.sample(scheduler, worker, tail, now=101, completion_status=completed)
    assert cache["chats"][0]["input_tokens"] == 48_533
    assert cache["chats"][0]["gpu_tokens"] == 48_532
    rows = build_rows(None, {"cache": cache, "scheduler": scheduler}, now_ms=101_000)
    assert rows[0]["context"] == 48_533
    assert rows[0]["cold"] == 1  # Do not guess the unprocessed output from KV length.

    # The idle count remains useful after the phase timer expires and in RAM.
    scheduler["updated_at"] = tail["updated_at"] = 200
    worker["residency"] = {"active": {"chat_id": OTHER, "generation": GEN},
                           "images": [{"chat_id": CHAT, "generation": GEN}]}
    assert probe.sample(scheduler, worker, tail, now=201, completion_status=completed)["chats"][0]["input_tokens"] == 48_533
    scheduler["requests"] = [{**request, "state": "paused", "input_tokens": 49_000}]
    assert probe.sample(scheduler, worker, tail, now=202, completion_status=completed)["chats"][0]["input_tokens"] == 49_000

    scheduler["requests"] = []
    for incompatible in (
        {**completed, "pid": 456},
        {**completed, "schema": "unknown"},
        {**completed, "recent": [{**completed["recent"][0], "generation": "e" * 64}]},
        {**completed, "recent": [{**completed["recent"][0], "total_tokens": 1}]},
    ):
        assert probe.sample(scheduler, worker, tail, now=203, completion_status=incompatible)["chats"][0]["input_tokens"] is None


def test_idle_backend_is_kept_live_by_tail_heartbeat_and_stale_memory_is_unknown(tmp_path):
    probe, scheduler, worker, tail, _ = fixture(tmp_path)
    tail["updated_at"] = 200
    assert probe.sample(scheduler, worker, tail, now=201)["chats"][0]["gpu_tokens"] == 47_000
    stale = probe.sample(scheduler, worker, tail, now=300)
    assert not stale["live"]
    assert stale["chats"][0]["gpu_tokens"] is None
    assert stale["chats"][0]["disk_tokens"] == 40_000
    assert not probe.sample(scheduler, {**worker, "switches": 4}, tail, now=201)["live"]


def test_idle_scheduler_observation_requires_same_live_worker_and_no_requests():
    scheduler = {"pid": 123, "updated_at": 10, "requests": []}
    tail = {"pid": 123, "updated_at": 200}
    observed = residency_module.observe_idle_scheduler(scheduler, tail, now=201)
    assert observed == {**scheduler, "updated_at": 200}
    assert scheduler["updated_at"] == 10
    for invalid in (
        None,
        {**tail, "pid": 124},
        {**tail, "updated_at": 100},
        {**tail, "updated_at": 999},
        {**tail, "updated_at": float("nan")},
    ):
        assert residency_module.observe_idle_scheduler(scheduler, invalid, now=201) is scheduler
    for state in ("running", "queued", "parked"):
        active = {**scheduler, "requests": [{"state": state}]}
        assert residency_module.observe_idle_scheduler(active, tail, now=201) is active


def test_missing_or_changed_blocks_are_unknown_without_reading_payloads(tmp_path):
    probe, scheduler, worker, tail, block = fixture(tmp_path)
    block.write_bytes(b"changed")
    row = probe.sample(scheduler, worker, tail, now=100)["chats"][0]
    assert row["disk_tokens"] is None
    block.unlink()
    assert probe.sample(scheduler, worker, tail, now=100)["chats"][0]["disk_tokens"] is None


def test_compaction_does_not_count_the_previous_generation_as_current(tmp_path):
    probe, scheduler, worker, tail, _ = fixture(tmp_path)
    new_generation = "e" * 64
    worker["residency"]["active"]["generation"] = new_generation
    worker["last_handover"] = "generation-replace"
    scheduler["requests"] = [
        {
            "chat_id": CHAT,
            "generation": new_generation,
            "state": "running",
            "computed_tokens": 0,
            "input_tokens": 4000,
        }
    ]
    rows = probe.sample(scheduler, worker, tail, now=100)["chats"]
    new = next(row for row in rows if row["generation"] == new_generation)
    assert new["gpu_tokens"] == new["ram_tokens"] == new["disk_tokens"] == 0


def test_unreadable_inventory_is_not_reported_as_an_empty_cache(tmp_path):
    probe = ResidencyProbe(tmp_path, ABI)
    sample = probe.sample(None, None, None, now=100)
    assert not sample["live"] and not sample["complete"] and not sample["chats"]


@pytest.mark.parametrize("state", ["running", "paused"])
def test_prefill_cannot_claim_the_old_disk_head_as_remaining_reusable_tokens(
    tmp_path, monkeypatch, state
):
    probe, scheduler, worker, tail, _ = fixture(tmp_path)
    monkeypatch.setattr(probe, "disk_heads", lambda: ({(CHAT, GEN): 234_774}, True))
    tail["chats"][0]["tokens"] = 237_918
    chat = {"chat_id": CHAT, "generation": GEN}
    scheduler["requests"] = [
        {**chat, "state": state, "computed_tokens": 16_384, "input_tokens": 238_880}
    ]
    if state == "paused":
        worker["residency"] = {"active": {"chat_id": OTHER, "generation": GEN}, "images": [chat]}
    row = next(
        row
        for row in probe.sample(scheduler, worker, tail, now=100)["chats"]
        if row["chat_id"] == CHAT
    )
    assert row["gpu_tokens"] + row["ram_tokens"] == 16_384
    assert row["disk_tokens"] == 16_384
    assert (
        row["input_tokens"] - max(row["gpu_tokens"], row["ram_tokens"], row["disk_tokens"])
        == 222_496
    )


def test_queued_restore_reservation_is_not_loaded_gpu_data_or_evidence_of_cold_prefill(tmp_path):
    probe, scheduler, worker, tail, _ = fixture(tmp_path)
    scheduler["requests"] = [
        {
            "chat_id": CHAT,
            "generation": GEN,
            "state": "queued",
            "computed_tokens": 47_000,
            "input_tokens": 48_000,
        }
    ]
    row = probe.sample(scheduler, worker, tail, now=100)["chats"][0]
    assert row["gpu_tokens"] is None
    assert row["disk_tokens"] == 47_000
    assert (CHAT, GEN) not in probe.progress
    scheduler["requests"][0]["state"] = "running"
    row = probe.sample(scheduler, worker, tail, now=100)["chats"][0]
    assert row["gpu_tokens"] == 47_000


@pytest.mark.parametrize("handover", ["activate", "generation-replace", "swap"])
def test_tool_continuation_does_not_turn_a_resident_gpu_bank_into_disk(tmp_path, handover):
    probe, scheduler, worker, tail, _ = fixture(tmp_path)
    worker["last_handover"] = handover
    request = {
        "chat_id": CHAT,
        "generation": GEN,
        "state": "running",
        "computed_tokens": 48_858,
        "input_tokens": 48_000,
    }
    scheduler["requests"] = [request]
    assert probe.sample(scheduler, worker, tail, now=100)["chats"][0]["gpu_tokens"] == 48_858
    scheduler["requests"] = []
    assert probe.sample(scheduler, worker, tail, now=101)["chats"][0]["gpu_tokens"] == 48_858
    scheduler["requests"] = [{**request, "state": "queued", "computed_tokens": 0}]
    row = probe.sample(scheduler, worker, tail, now=102)["chats"][0]
    assert row["gpu_tokens"] == 48_858
    assert row["disk_saved_tokens"] == 40_000
    # Additional reserved restore tokens are not yet in the retained GPU bank.
    scheduler["requests"][0]["computed_tokens"] = 60_000
    assert probe.sample(scheduler, worker, tail, now=103)["chats"][0]["gpu_tokens"] == 48_858


def test_confirmed_zero_token_cache_miss_reports_cold_without_erasing_the_backup(tmp_path):
    probe, scheduler, worker, tail, _ = fixture(tmp_path)
    scheduler["requests"] = [
        {
            "chat_id": CHAT,
            "generation": GEN,
            "state": "running",
            "computed_tokens": 48_858,
            "input_tokens": 49_000,
        }
    ]
    probe.sample(scheduler, worker, tail, now=100)
    scheduler["requests"][0]["computed_tokens"] = 0
    row = probe.sample(scheduler, worker, tail, now=101)["chats"][0]
    assert row["gpu_tokens"] == row["ram_tokens"] == row["disk_tokens"] == 0
    assert row["disk_saved_tokens"] == 40_000


def test_disk_saved_counts_only_verified_publications_and_resets_on_compaction(tmp_path):
    probe, scheduler, worker, tail, _ = fixture(tmp_path)
    path = probe.managed / CHAT / "chat.json"
    first = probe.sample(scheduler, worker, tail, now=100)["chats"][0]
    assert first["disk_tokens"] == 47_000  # Includes the volatile tail.
    assert first["disk_saved_tokens"] == 40_000
    metadata = json.loads(path.read_text())
    metadata["publication"] = {"tokens": 47_000, "result": "rolled_back"}
    path.write_text(json.dumps(metadata))
    assert probe.sample(scheduler, worker, tail, now=101)["chats"][0]["disk_saved_tokens"] == 40_000
    metadata["tokens"] = 47_000
    metadata["publication"]["result"] = "committed"
    path.write_text(json.dumps(metadata))
    assert probe.sample(scheduler, worker, tail, now=102)["chats"][0]["disk_saved_tokens"] == 47_000

    new_generation = "e" * 64
    metadata.update(generation=new_generation, head=[], tokens=0, verified_head={})
    path.write_text(json.dumps(metadata))
    worker["residency"]["active"]["generation"] = new_generation
    new = next(
        row
        for row in probe.sample(scheduler, worker, tail, now=103)["chats"]
        if row["generation"] == new_generation
    )
    # Retained old files/tail never count for the new chat state.
    assert new["disk_saved_tokens"] == 0


def test_disk_backup_survives_gpu_telemetry_gaps_but_requires_verified_files(tmp_path):
    probe, scheduler, worker, tail, block = fixture(tmp_path)
    scheduler["switches"] += 1
    during = probe.sample(scheduler, worker, tail, now=100)["chats"][0]
    assert during["gpu_tokens"] is None
    assert during["disk_saved_tokens"] == 40_000
    block.write_bytes(b"changed synthetic block")
    assert probe.sample(scheduler, worker, tail, now=101)["chats"][0]["disk_saved_tokens"] is None


def test_legacy_monitor_sample_cannot_mistake_the_ram_tail_for_durable_coverage(tmp_path):
    probe, scheduler, worker, tail, _ = fixture(tmp_path)
    modern = probe.sample(scheduler, worker, tail, now=100)
    legacy = legacy_sample(modern)
    assert modern["schema"] == "urn:qwen-r9700:cache-residency:v3"
    assert legacy["schema"] == "urn:qwen-r9700:cache-residency:v1"
    assert legacy["chats"][0]["disk_tokens"] == 47_000
    assert "disk_saved_tokens" not in legacy["chats"][0]
    assert modern["chats"][0]["disk_saved_tokens"] == 40_000


def test_incoherent_handover_does_not_cap_saved_disk_coverage(tmp_path):
    probe, scheduler, worker, tail, _ = fixture(tmp_path)
    worker["switches"] += 1
    scheduler["requests"] = [
        {
            "chat_id": CHAT,
            "generation": GEN,
            "state": "running",
            "computed_tokens": 1000,
            "input_tokens": 48_000,
        }
    ]
    row = probe.sample(scheduler, worker, tail, now=100)["chats"][0]
    assert row["gpu_tokens"] is None
    assert row["disk_tokens"] == 47_000


@pytest.mark.parametrize("disk_tokens", [None, 0])
def test_other_chat_compaction_does_not_forget_idle_ram_coverage(
    tmp_path, monkeypatch, disk_tokens
):
    probe, scheduler, worker, tail, _ = fixture(tmp_path)
    # An unpublished or unverified disk head cannot reconstruct a forgotten
    # memory count. These are synthetic counts, with no transcript or KV reads.
    monkeypatch.setattr(probe, "disk_heads", lambda: ({(CHAT, GEN): disk_tokens}, True))
    tail["chats"] = []
    scheduler["requests"] = [
        {
            "chat_id": CHAT,
            "generation": GEN,
            "state": "running",
            "computed_tokens": 35_207,
            "input_tokens": 35_000,
        }
    ]
    assert probe.sample(scheduler, worker, tail, now=100)["chats"][0]["gpu_tokens"] == 35_207

    scheduler["requests"] = []
    scheduler["switches"] = worker["switches"] = 4
    worker["residency"] = {
        "active": {"chat_id": OTHER, "generation": GEN},
        "images": [{"chat_id": CHAT, "generation": GEN}],
    }
    assert probe.sample(scheduler, worker, tail, now=101)["chats"][0]["ram_tokens"] == 35_207

    # The other chat compacts. Scheduler admission precedes the worker's
    # generation replacement, so the two atomic status files disagree briefly.
    scheduler["switches"] = 5
    during = probe.sample(scheduler, worker, tail, now=102)
    assert not during["live"]
    assert during["chats"][0]["ram_tokens"] is None
    worker["switches"] = 5
    worker["last_handover"] = "generation-replace"
    worker["residency"]["active"]["generation"] = "e" * 64
    after = probe.sample(scheduler, worker, tail, now=103)
    assert after["live"]
    assert after["chats"][0]["gpu_tokens"] == 0
    assert after["chats"][0]["ram_tokens"] == 35_207
    assert after["chats"][0]["disk_tokens"] == disk_tokens


@pytest.mark.parametrize(
    "invalidate", ["eviction", "generation", "restart", "stale", "missed_handover", "reset"]
)
def test_remembered_memory_coverage_requires_the_same_live_bank(tmp_path, invalidate):
    probe, scheduler, worker, tail, _ = fixture(tmp_path)
    probe.sample(scheduler, worker, tail, now=100)
    probe.progress[(CHAT, GEN)] = 48_532
    scheduler["switches"] += 1
    probe.sample(scheduler, worker, tail, now=101)
    worker["switches"] = scheduler["switches"]
    now = 102
    if invalidate == "eviction":
        worker["residency"]["active"] = None
    elif invalidate == "generation":
        worker["residency"]["active"]["generation"] = "e" * 64
    elif invalidate == "restart":
        scheduler["pid"] = worker["pid"] = tail["pid"] = 456
    elif invalidate == "missed_handover":
        scheduler["switches"] = worker["switches"] = 6
    elif invalidate == "reset":
        scheduler["switches"] = worker["switches"] = 0
    else:
        now = 300
    probe.sample(scheduler, worker, tail, now=now)
    assert (CHAT, GEN) not in probe.progress


def test_phase_file_notifications_wake_the_shared_probe_without_faster_polling(tmp_path):
    import threading
    import time

    from qwen_r9700_lab.radiance_cache_residency import StatusChanges

    changes = StatusChanges(str(tmp_path))
    assert changes.fd >= 0

    def publish():
        time.sleep(0.02)
        stage = tmp_path / "phase.tmp"
        stage.write_text("{}")
        stage.replace(tmp_path / "qwen-radiance-fair-public-phases.json")

    thread = threading.Thread(target=publish)
    thread.start()
    try:
        start = time.monotonic()
        changes.wait(5)
        assert time.monotonic() - start < 1
    finally:
        thread.join()
        changes.close()
    assert changes.fd == -1


def test_public_phases_keep_round_counters_without_exporting_checkpoint_keys():
    row = {"last_round_ms": 43.7, "acceptance_rate_3s": 0.61,
           "response_end_tokens": None, "local_response_end_tokens": 233181}
    source = {"schema": "urn:qwen-r9700:request-phases:v2",
              "requests": [row], "recent": [{**row, "response_end_tokens": 239001}]}
    public = public_request_phases(source)
    for section in ("requests", "recent"):
        assert public[section] == [{"last_round_ms": 43.7, "acceptance_rate_3s": 0.61}]
        assert "response_end_tokens" in source[section][0]
    assert public_request_phases(None) is None


def test_public_progress_requires_opt_in_without_changing_legacy_round_metrics():
    progress = {"completed_blocks": 3, "total_blocks": 159, "status": "loading"}
    row = {"last_round_ms": 43.7, "acceptance_rate_3s": 0.61,
           "cache_load_progress": progress, "response_end_tokens": 239001,
           "local_response_end_tokens": 239000}
    source = {"requests": [row], "recent": [dict(row)]}
    legacy = public_request_phases(source)
    detailed = public_request_phases(source, include_progress=True)
    for section in ("requests", "recent"):
        assert legacy[section] == [{"last_round_ms": 43.7, "acceptance_rate_3s": 0.61}]
        assert detailed[section] == [{**legacy[section][0], "cache_load_progress": progress}]
        assert source[section][0] == row


def test_public_worker_keeps_residency_without_exporting_memory_policy():
    source = {"pid": 1234, "allocated_bytes": 100,
              "host_page_policy": "no_hugepage_promotion", "host_page_policy_bytes": 4096,
              "residency": {"active": None, "images": []}}
    public = public_worker_status(source)
    assert public == {"pid": 1234, "allocated_bytes": 100,
                      "residency": {"active": None, "images": []}}
    assert source["host_page_policy_bytes"] == 4096
    assert public_worker_status(None) is None


def test_round_acceptance_restores_last_numeric_round_after_target_only_phase(tmp_path):
    path = tmp_path / "rounds.jsonl"
    path.write_text(
        json.dumps(
            {
                "schema": "urn:qwen-r9700:decode-rounds:v1",
                "pid": 123,
                "observed_at_ms": 1000,
                "chat_id": CHAT,
                "generation": GEN,
                "round": 17,
                "round_ms": 43.7,
                "draft_tokens": 7,
                "accepted_tokens": 5,
                "acceptance_rate": 5 / 7,
                "private_text": "must not be transported",
            }
        )
        + "\n"
    )
    feed = RoundAcceptance(path)
    feed.read()
    phases = {
        "pid": 123,
        "requests": [],
        "recent": [
            {"chat_id": CHAT, "generation": GEN, "last_acceptance_rate": None},
            {"chat_id": OTHER, "generation": GEN, "last_acceptance_rate": 0.25},
        ],
    }
    phases["updated_at"] = 1.0
    restored = restore_last_round_acceptance(phases, feed)
    assert restored["recent"][0]["acceptance_rate_3s"] == pytest.approx(5 / 7)
    assert restored["recent"][1]["last_acceptance_rate"] == 0.25
    assert restored["recent"][1]["acceptance_rate_3s"] is None
    assert "private_text" not in json.dumps(restored)


def test_round_acceptance_reads_appends_incrementally_and_ignores_invalid_rates(tmp_path):
    path = tmp_path / "rounds.jsonl"
    feed = RoundAcceptance(path)
    path.write_text(
        json.dumps(
            {
                "schema": "urn:qwen-r9700:decode-rounds:v1",
                "pid": 123,
                "observed_at_ms": 1000,
                "chat_id": CHAT,
                "generation": GEN,
                "draft_tokens": 2,
                "accepted_tokens": 1,
                "round_ms": 40.0,
                "acceptance_rate": 0.5,
            }
        )
        + "\n"
    )
    feed.read()
    assert feed.rolling_rate((CHAT, GEN), 123, 1000) == pytest.approx(0.5)
    with path.open("a") as stream:
        stream.write(
            json.dumps(
                {
                    "schema": "urn:qwen-r9700:decode-rounds:v1",
                    "pid": 123,
                    "observed_at_ms": 1500,
                    "chat_id": CHAT,
                    "generation": GEN,
                    "draft_tokens": 2,
                    "accepted_tokens": 1,
                    "round_ms": 40.0,
                    "acceptance_rate": 1.5,
                }
            )
            + "\n"
        )
    feed.read()
    assert feed.rolling_rate((CHAT, GEN), 123, 1500) == pytest.approx(0.5)
    with path.open("a") as stream:
        stream.write(
            json.dumps(
                {
                    "schema": "urn:qwen-r9700:decode-rounds:v1",
                    "pid": 123,
                    "observed_at_ms": 2000,
                    "chat_id": CHAT,
                    "generation": GEN,
                    "draft_tokens": 2,
                    "accepted_tokens": 2,
                    "round_ms": 40.0,
                    "acceptance_rate": 6 / 7,
                }
            )
            + "\n"
        )
    feed.read()
    assert feed.rolling_rate((CHAT, GEN), 123, 2000) == pytest.approx(3 / 4)


def test_round_acceptance_reads_bounded_rotated_predecessor(tmp_path):
    path = tmp_path / "rounds.jsonl"
    path.with_name("rounds.jsonl.1").write_text(
        json.dumps(
            {
                "schema": "urn:qwen-r9700:decode-rounds:v1",
                "pid": 123,
                "observed_at_ms": 1000,
                "chat_id": CHAT,
                "generation": GEN,
                "draft_tokens": 7,
                "accepted_tokens": 2,
                "round_ms": 40.0,
                "acceptance_rate": 2 / 7,
            }
        )
        + "\n"
    )
    feed = RoundAcceptance(path)
    feed.read()
    assert feed.rolling_rate((CHAT, GEN), 123, 1000) == pytest.approx(2 / 7)


def test_idle_reuse_revision_tracks_publication_and_backend_identity(tmp_path):
    probe, scheduler, worker, tail, block = fixture(tmp_path)
    scheduler.update(cache_preview_instance="1" * 32, cache_preview_admissions=12)
    first = probe.sample(scheduler, worker, tail, now=100)
    prior = first["chats"][0]["reuse_revision"]
    assert prior and first["reuse_revision"]
    heartbeat = probe.sample(scheduler, worker, tail, now=100.5)
    assert heartbeat["chats"][0]["reuse_revision"] == prior
    assert heartbeat["reuse_revision"] == first["reuse_revision"]

    # A same-count replacement must still invalidate the previous proof.
    manifest = block.parent.parent.parent / "chat.json"
    replacement = manifest.with_suffix(".new")
    replacement.write_bytes(manifest.read_bytes())
    replacement.replace(manifest)
    next_sample = probe.sample(scheduler, worker, tail, now=101)
    assert next_sample["chats"][0]["disk_saved_tokens"] == first["chats"][0]["disk_saved_tokens"]
    assert next_sample["chats"][0]["reuse_revision"] != prior

    # Short requests can complete between observations and keep the same counts.
    scheduler["cache_preview_admissions"] += 1
    next_admission = probe.sample(scheduler, worker, tail, now=101)
    assert next_admission["reuse_revision"] != next_sample["reuse_revision"]
    scheduler["cache_preview_instance"] = "2" * 32
    restart = probe.sample(scheduler, worker, tail, now=101)
    assert restart["reuse_revision"] != next_admission["reuse_revision"]
    scheduler["requests"] = [{"chat_id": CHAT, "generation": GEN, "state": "queued",
                              "computed_tokens": 0, "input_tokens": 48_000}]
    busy = probe.sample(scheduler, worker, tail, now=101)
    assert busy["reuse_revision"] is None
    assert busy["chats"][0]["reuse_revision"] is None
    assert "reuse_revision" not in legacy_sample(first)


def test_split_host_mount_requires_exact_snapshot_source():
    root = residency_module.DEFAULT_ROOT
    metadata = backend_metadata(root)
    snapshot = {"Destination": "/cache/snapshots", "Source": "/mnt/ai-nvme/llm/qwen/snapshots/qwen3.8"}
    for mounts in ([], [dict(snapshot, Source="/wrong")], [snapshot, snapshot]):
        with pytest.raises(ValueError, match="snapshot mount"):
            residency_module.backend_namespace(dict(metadata, mounts=metadata["mounts"] + mounts), root)
    metadata["mounts"].append(snapshot)
    assert residency_module.backend_namespace(metadata, root) == ABI
