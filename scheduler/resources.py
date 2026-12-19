"""Host-side GPU admission. Called under the device lock and by systemd guards."""

import json

import chat_backend as chat
import host_control
import parking

from telemetry.usage import budget_path, budgets, read_peaks, current_residency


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
    # A suspended fleet still owns a service. Exclude only the invocation
    # verified by the parking receipt, never a merely idle or stale process.
    visible = parking.peers(cfg, target)
    peers = [n for n in gpu_workers(visible) if n != target]
    owners = []
    for name, peer in visible.items():
        if name == target or peer["device"] != "gpu":
            continue
        state = service(peer)["ActiveState"]
        if state in chat.STOPPED:
            continue
        if peer.get("gpu_policy") != "shared" or worker["device"] == "gpu":
            return f"{name} owns the R9700"
        if state != "active":
            return f"{name} is changing state"
        if peer["kind"] == "chat":
            adapter = chat.FleetBackend(name, cfg["profiles"][name], host_control)
            try:
                if not adapter.identity():
                    return f"{name} is changing state"
                fleet = adapter.fleet()
            except RuntimeError:
                return f"Cannot verify {name} GPU activity"
            if (
                fleet.get("state") != "resident"
                or fleet["in_flight"]
                or fleet["waiting"]
                or fleet.get("doing")
            ):
                return f"{name} is busy or changing state"
        owners.append(name)
    if len(owners) > 1:
        return "Conflicting GPU owners"
    peers.extend(owners)
    if not peers and not chat.gpu_is_free(host_control):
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
    # The driver already charges resident bytes. Reserve only unused growth
    # for each live peer. If attribution fails, reserve its full allowance.
    resident = current_residency(cfg) if peers else {}
    for name in peers:
        if name not in limits:
            return f"Unknown GPU budget for {name}"
        remaining += max(0, limits[name] - resident.get(name, 0) // 2**20)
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
    if active and not (
        workers[target]["kind"] == "transcription"
        and workers[target].get("gpu_policy") == "shared"
    ):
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
