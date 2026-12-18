"""Host-side GPU admission. Called under the device lock and by systemd guards."""

import http.client
import json

import chat_backend as chat
import host_control

from telemetry.usage import budget_path, budgets, read_peaks


def service(worker):
    return host_control.managed_service_state(worker["unit"], worker["model"])


def check_peers(workers, target):
    for name, worker in workers.items():
        if (
            name != target
            and worker["device"] == "gpu"
            and service(worker)["ActiveState"] not in chat.STOPPED
        ):
            raise RuntimeError(f"{name} owns the R9700")
    if not chat.gpu_is_free(host_control):
        raise RuntimeError("Unclaimed R9700 memory in use")


def gpu_workers(workers):
    return [
        name
        for name, worker in workers.items()
        if worker["adapter"] == "python"
        and host_control.managed_service_state(worker["gpu_unit"], name)["ActiveState"]
        not in chat.STOPPED
    ]


def worker_conflict(cfg, target):
    """Return a reason to defer GPU admission, without disturbing the current owner."""
    workers = cfg["workers"]
    worker = workers[target]
    if worker.get("cpu_only"):
        return f"{target} only supports CPU execution"
    for name, peer in workers.items():
        if peer.get("gpu_policy") != "exclusive":
            continue
        if service(peer)["ActiveState"] not in chat.STOPPED:
            return f"{name} owns the R9700"
    share = cfg["gpu"]["share_with"]
    qwen = service(workers[share])
    peers = [n for n in gpu_workers(workers) if n != target]
    if qwen["ActiveState"] not in chat.STOPPED:
        adapter = chat.FleetBackend(share, cfg["profiles"][share], host_control)
        try:
            if qwen["ActiveState"] != "active" or not adapter.identity():
                return "Qwen4 is changing state"
            fleet = adapter.fleet()
        except RuntimeError:
            return "Cannot verify Qwen4 GPU activity"
        if (
            fleet.get("state") != "resident"
            or fleet["in_flight"]
            or fleet["waiting"]
            or fleet.get("doing")
        ):
            return "Qwen4 is busy or changing state"
    elif not peers and not chat.gpu_is_free(host_control):
        return "Unclaimed R9700 memory in use"

    # Account for each peer's remaining budget, including workers still loading.
    # Never spend the last 3 GiB while the chat engine can grow its cache.
    peaks = read_peaks(workers, budget_path())
    try:
        from worker_layout import selected

        release, _ = selected(cfg["drive"], target)
        row = json.loads(budget_path().read_text()).get(target, {})
        if release.name == row.get("build"):
            measured = row.get("shapes", {}).get(row.get("profile"))
            if type(measured) is int and measured > 0:
                peaks[target] = measured
        else:
            peaks.pop(target, None)
    except (OSError, ValueError, AttributeError, KeyError, RuntimeError):
        pass
    limits = budgets(workers, peaks)
    remaining = cfg["gpu"]["headroom_mib"] + limits[target]
    for name in peers:
        other = workers[name]
        reserved = 0
        try:
            connection = http.client.HTTPConnection(
                "127.0.0.1", other["port"], timeout=1
            )
            try:
                connection.request("GET", "/health")
                info = json.loads(connection.getresponse().read(4096))
                if info.get("device") == "gpu" and info.get("model") == other["model"]:
                    reserved = info["allocated_bytes"] // 2**20
            finally:
                connection.close()
        except (OSError, ValueError, KeyError, http.client.HTTPException):
            pass
        remaining += max(0, limits[name] - reserved)
    total = host_control.resource_number(
        chat.GPU_USED.with_name("mem_info_vram_total"), 2**53 - 1
    )
    used = host_control.resource_number(chat.GPU_USED, 2**53 - 1)
    if not total or used is None or total - used < remaining * 2**20:
        return f"R9700 needs at least {remaining} MiB free for {target}"
    return None


def start_conflict(workers, target):
    """Allow reattaching to the current owner, never evict a GPU peer here."""
    if service(workers[target])["ActiveState"] not in chat.STOPPED:
        return None
    active = gpu_workers(workers)
    if active:
        return active[0] + "-active"
    for name, worker in workers.items():
        if name == target or worker["device"] != "gpu":
            continue
        if workers[target]["kind"] == worker["kind"] == "chat":
            # The chat adapter performs a verified, reversible handoff.
            continue
        if service(worker)["ActiveState"] not in chat.STOPPED:
            return name + "-active"
    return None


def verify_stop(worker, request):
    expected = request.get("expected_invocation")
    if expected and service(worker).get("InvocationID") != expected:
        raise RuntimeError("Worker changed since automatic startup")
