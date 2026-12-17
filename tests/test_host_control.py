"""Exercise the host policy without an engine, service or GPU."""

import fcntl
import os

import host_control as host
import pytest


def test_gpu_lock_compatible_with_existing_clients(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    path = tmp_path / "coherence-r9700-model.lock"
    with host.gpu_model_lock(read_only=True):
        assert not path.exists()
    with host.gpu_model_lock():
        assert path.exists()
        with pytest.raises(host.GpuModelLockBusy), host.gpu_model_lock(read_only=True):
            pytest.fail("shared lock acquired while exclusive lock was held")
    with (
        host.gpu_model_lock(read_only=True),
        host.gpu_model_lock(read_only=True),
        pytest.raises(host.GpuModelLockBusy),
        host.gpu_model_lock(),
    ):
        pytest.fail("exclusive lock acquired during observation")


def test_host_readings_are_available_without_a_worker(tmp_path):
    card = tmp_path / "card0/device"
    card.mkdir(parents=True)
    (card / "vendor").write_text("0x1002")
    (card / "mem_info_vram_used").write_text("1024")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 100 kB\nMemAvailable: 20 kB\n")
    sample = host.host_resources(tmp_path, meminfo)
    assert sample["ram"]["used_bytes"] == 80 * 1024
    assert sample["gpu"]["vram_used_bytes"] == 1024


class Worker(host.ManagedOperation):
    def status(self, **kwargs):
        return {"operation": host.bounded_json(self.record_path)}

    def operation_complete(self, action, current):
        return False

    def detach(self, action, descriptor):
        self.worker(action, os.dup(descriptor))

    def start(self, deadline):
        pass

    def stop(self, deadline):
        raise RuntimeError("stop refused\ninternal detail")


def test_operations_are_serialized_and_failures_are_recorded(tmp_path):
    worker = Worker(tmp_path / "backend")
    started = worker.execute("start")["operation"]
    assert started["status"] == "complete"
    lock = worker.lock()
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        worker.record(status="pending")
        assert worker.execute("start")["operation"]["id"] == started["id"]
        with pytest.raises(RuntimeError, match="another backend operation"):
            worker.execute("stop")
    finally:
        os.close(lock)
    failed = worker.execute("stop")["operation"]
    assert failed["status"] == "failed"
    assert failed["error"] == "stop refused"
    assert failed["id"] != started["id"]
    assert not worker.busy()
