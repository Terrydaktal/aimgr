from telemetry import usage
import registry


def test_usage_splits_concurrent_gpu_time_and_excludes_cpu(monkeypatch):
    now = [10.0]
    monkeypatch.setattr(usage.time, "monotonic", lambda: now[0])
    account = usage.Usage()
    account.sample({"utilization_percent": 50}, {"qwen4": 1200})
    with account.request("qwen4", "pi", "gpu"), account.request("ocr", "iris", "cpu"):
        now[0] += 1
        with account.request("qwen4", "other", "gpu"):
            now[0] += 1
    r = account.report(["qwen4", "ocr"])
    assert r["pi"]["qwen4"]["gpu_slot_seconds"] == 1.5
    assert r["pi"]["qwen4"]["estimated_gpu_busy_seconds"] == 0.75
    assert r["pi"]["qwen4"]["peak_worker_vram_bytes"] == 1200
    assert r["other"]["qwen4"]["gpu_slot_seconds"] == 0.5
    assert r["iris"]["ocr"]["cpu_request_seconds"] == 2
    assert r["iris"]["ocr"]["gpu_slot_seconds"] == 0
    assert not account.active


def test_worker_memory_identity_and_unknowns(tmp_path):
    workers = registry.generate()["workers"]
    clients = []
    for pid, group, comm in [
        (1, workers["clip"]["gpu_unit"], "python"),
        (2, "container", "radiance"),
        (3, "unrelated", "python"),
    ]:
        p = tmp_path / str(pid)
        p.mkdir()
        (p / "cgroup").write_text("0::/user.slice/" + group + "\n")
        (p / "comm").write_text(comm)
        clients.append({"pid": pid, "vram_bytes": pid * 1024})
    assert usage.resident(workers, clients, tmp_path) == {"clip": 1024, "qwen4": 2048}


def test_memory_budget_never_goes_below_configured_minimum():
    workers = registry.generate()["workers"]
    limits = usage.budgets(workers, {"clip": 2400 * usage.MIB, "ocr": usage.MIB})
    assert limits["clip"] == 2700
    assert limits["ocr"] == workers["ocr"]["budget_mib"]
