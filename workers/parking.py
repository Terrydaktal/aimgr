"""Native fleet suspension, fenced by the exact systemd invocation.

Only aimgr's automatic audio handover can request a park. A parked process
still owns its service and disk store. Never infer GPU availability from just
the service name or a saved token.
"""

import http.client
import os
from pathlib import Path
import time
from urllib.parse import quote

import chat_backend as chat
import host_control


def receipt():
    return (
        Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
        / "aimgr-parked-fleet"
    )


def fleet(cfg):
    name = cfg["gpu"]["fleet"]
    return chat.FleetBackend(name, cfg["profiles"][name], host_control)


def held(adapter):
    try:
        token = receipt().read_text().strip()
    except FileNotFoundError:
        return None
    if not chat.INVOCATION_ID.fullmatch(token):
        return None
    if adapter.service().get("InvocationID") != token:
        return None
    if not adapter.identity():
        return None
    return token


def peers(cfg, target):
    workers = cfg["workers"]
    if not receipt().exists() or workers[target]["kind"] == "chat":
        return workers
    # An image/text worker can join a verified audio handover. Do not grant
    # access in the gap between parking chat and starting transcription.
    audio = workers[cfg["audio"]]
    joining = target != cfg["audio"]
    if joining and (
        audio.get("gpu_policy") != "shared"
        or host_control.managed_service_state(audio["unit"], audio["model"])[
            "ActiveState"
        ]
        != "active"
    ):
        return workers
    a = fleet(cfg)
    token = held(a)
    if token:
        row = a.fleet()
        if row.get("state") == "parked" and not (
            row["in_flight"]
            or row["waiting"]
            or row.get("doing")
            or row.get("vram_bytes_per_card")
        ):
            # Reassert the same admission fence at the final systemd guard.
            a.set_admission(token, admit=False)
            if held(a) == token and (
                joining or chat.gpu_is_free(host_control) or gpu_remainder_clear(cfg)
            ):
                return {key: w for key, w in workers.items() if key != a.name}
    return workers


def gpu_remainder_clear(cfg):
    """A recycled audio worker may leave admitted image or text workers resident."""
    from telemetry.usage import current_residency

    used = host_control.resource_number(chat.GPU_USED, 2**53 - 1)
    if used is None:
        return False
    known = sum(
        value
        for name, value in current_residency(cfg).items()
        if cfg["workers"][name].get("gpu_policy") == "opportunistic"
    )
    return 0 <= used - known < 2 * 2**30


def action(adapter, op):
    try:
        adapter.request(
            "/admin/models/" + quote(adapter.profile["model"], safe="") + "/" + op,
            payload={},
            timeout=120,
        )
    except http.client.HTTPException as exc:
        raise RuntimeError("Fleet action interrupted") from exc
    return adapter.fleet()["state"]


def suspend(adapter, state):
    token = state.service.get("InvocationID", "")
    if (
        not chat.INVOCATION_ID.fullmatch(token)
        or not state.identity
        or state.service.get("Restart") != "no"
    ):
        raise RuntimeError("Invalid native invocation")
    adapter.idle()
    adapter.set_admission(token, admit=False)
    try:
        if adapter.observe() != state:
            raise RuntimeError("Fleet changed during park")
        path = receipt()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(token)
        tmp.replace(path)
        if action(adapter, "park") != "parked":
            raise RuntimeError("Fleet did not park")
        # Fleet counts its private spare allocations as free. Only the
        # kernel's number tells us that a second process can use the card.
        until = time.monotonic() + 2
        while not chat.gpu_is_free(host_control):
            if time.monotonic() >= until:
                if adapter.observe() != state:
                    raise RuntimeError("Fleet changed during park")
                return False  # Keep the admission fence for graceful stop.
            time.sleep(0.1)
        if adapter.observe() != state:
            raise RuntimeError("Fleet changed during park")
        return True
    except chat.ERRORS:
        if adapter.observe() == state and adapter.fleet()["state"] == "resident":
            adapter.set_admission(token, admit=True)
            receipt().unlink(missing_ok=True)
        raise


def can_restore_with(cfg, active, expected):
    """Under the host lock, require the exact leased processes and enough growth room."""
    from telemetry.usage import budget_path, budgets, current_residency, read_peaks

    workers = cfg["workers"]
    target = cfg["gpu"]["fleet"]
    if (
        not expected
        or set(active) != set(expected)
        or workers[target].get("gpu_policy") != "shared"
    ):
        return False
    resident = current_residency(cfg)
    limits = budgets(workers, read_peaks(workers, budget_path()))
    used = host_control.resource_number(chat.GPU_USED, 2**53 - 1)
    total = host_control.resource_number(
        chat.GPU_USED.with_name("mem_info_vram_total"), 2**53 - 1
    )
    if not total or used is None or target not in limits:
        return False
    required = (cfg["gpu"]["headroom_mib"] + limits[target]) * 2**20
    known = 0
    for name in active:
        w = workers[name]
        if (
            w.get("gpu_policy") != "opportunistic"
            or name not in limits
            or not resident.get(name)
        ):
            return False
        state = host_control.managed_service_state(w["gpu_unit"], name)
        if (
            state["ActiveState"] != "active"
            or not expected[name]
            or state.get("InvocationID") != expected[name]
        ):
            return False
        known += resident[name]
        required += max(0, limits[name] * 2**20 - resident[name])
    return 0 <= used - known < 2 * 2**30 and total - used >= required


def restore(cfg, *, retained=False):
    a = fleet(cfg)
    token = held(a)
    if not token:
        return None
    row = a.fleet()
    if row["state"] != "resident":
        if row["state"] != "parked":
            raise RuntimeError("Native worker is changing state")
        if not retained:
            chat.wait_for_gpu(host_control)
        elif (
            row.get("vram_bytes_per_card")
            or row.get("in_flight")
            or row.get("waiting")
            or row.get("doing")
        ):
            raise RuntimeError("Parked chat is still using the device")
        start = time.monotonic()
        if action(a, "load") != "resident":
            raise RuntimeError("Native restore did not complete")
        elapsed = round((time.monotonic() - start) * 1000)
    else:
        elapsed = 0
    if held(a) != token:
        raise RuntimeError("Native invocation changed during restore")
    a.set_admission(token, admit=True)
    receipt().unlink(missing_ok=True)
    return dict(
        target=a.name,
        active_invocation_id=token,
        invocation_id=None,
        restored=True,
        restore_ms=elapsed,
        stopped=False,
    )
