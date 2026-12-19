"""Run blocking host operations outside the gateway event loop."""

import fcntl
import json
import os
import sys
import time

import chat_backend as chat
import host_control
import parking
import radiance_backend as backend
from resources import (
    check_peers,
    gpu_workers,
    service,
    start_conflict,
    verify_stop,
    worker_conflict,
)

from registry import CONFIG


def python_worker(req, cfg):
    target = req["target"]
    worker = cfg["workers"][target]
    requested = req.get("device") or "auto"
    if worker.get("cpu_only"):
        if requested == "gpu" or req["action"] == "promote":
            raise ValueError(f"{target} only supports CPU execution")
        requested = "cpu"
    starting = req["action"] in ("start", "load")
    gpu = {**worker, "unit": worker["gpu_unit"]}
    cpu_active = service(worker)["ActiveState"] not in chat.STOPPED
    gpu_active = service(gpu)["ActiveState"] not in chat.STOPPED
    if gpu_active and cpu_active:
        raise RuntimeError(f"Conflicting {target} units")
    if req["action"] == "promote":
        if not cpu_active or gpu_active or not req.get("expected_invocation"):
            raise RuntimeError("CPU worker no longer available")
        if reason := worker_conflict(cfg, target):
            print(json.dumps({"state": "busy", "reason": reason}))
            return chat.DEFERRED
        verify_stop(worker, req)
        unit_command(worker, "stop")
        try:
            return auxiliary(gpu, "start", device="gpu", started=True)
        except chat.ERRORS:
            if service(gpu)["ActiveState"] not in chat.STOPPED:
                raise
            return auxiliary(
                worker,
                "start",
                device="cpu",
                started=True,
                fallback_reason="GPU startup failed",
            )
    if not starting:
        selected_worker = gpu if gpu_active else worker
        verify_stop(selected_worker, req)
        return auxiliary(selected_worker, req["action"])
    reason = None
    if cpu_active or gpu_active:
        selected = "gpu" if gpu_active else "cpu"
        if requested not in ("auto", selected):
            raise RuntimeError(
                f"{target} already runs on {selected}. Stop it before changing devices."
            )
    elif requested == "cpu":
        selected = "cpu"
    else:
        reason = worker_conflict(cfg, target)
        if reason and requested == "gpu":
            print(json.dumps({"target": target, "state": "busy", "reason": reason}))
            return chat.DEFERRED
        selected = "cpu" if reason else "gpu"
    return auxiliary(
        gpu if selected == "gpu" else worker,
        req["action"],
        started=not (cpu_active or gpu_active),
        device=selected,
        fallback_reason=reason,
    )


def run(req, cfg):
    profiles, workers = cfg["profiles"], cfg["workers"]
    legacy = cfg["legacy"]
    contract = dict(cfg["contract"], unit=workers[legacy]["unit"])
    target, action = req["target"], req["action"]
    if action == "current":
        return chat.current_on_host(backend, contract, profiles, host=host_control)
    if action == "guard-worker":
        if reason := worker_conflict(cfg, target):
            raise RuntimeError(reason)
        return 0
    if action == "guard":
        if target == cfg["audio"] and workers[target]["gpu_policy"] == "shared":
            if reason := worker_conflict(cfg, target):
                raise RuntimeError(reason)
            return 0
        if gpu_workers(workers):
            raise RuntimeError("A Python worker is using the R9700")
        check_peers(parking.peers(cfg, target), target)
        if target == legacy:
            backend.Controller(contract).verify_release()
        return 0
    if action == "shutdown":
        backend.Controller(contract).stop(time.monotonic() + 900)
        return 0
    if action == "verify":
        import runpy

        backend.Controller(contract).verify_release()
        # Verify the pinned tail helper imports in the deployed package layout
        # before switching any worker or closing admission.
        if not callable(
            runpy.run_path(contract["cache_module"]).get("request_tail_flush")
        ):
            raise ValueError("Snapshot tail flush helper unavailable")
        return 0
    if workers[target]["adapter"] == "python":
        with host_control.gpu_model_lock():
            return python_worker(req, cfg)
    if (
        action in ("start", "load", "handoff")
        or (action == "legacy" and req["operation"] == "start")
    ) and (reason := start_conflict(parking.peers(cfg, target), target)):
        print(json.dumps({"target": target, "state": "busy", "reason": reason}))
        return chat.DEFERRED
    if action == "legacy":
        print(json.dumps(backend.Controller(contract).execute(req["operation"])))
        return 0
    if target in profiles and action in ("start", "load", "handoff"):
        if target == cfg["gpu"]["fleet"] and parking.receipt().exists():
            with host_control.gpu_model_lock():
                if reason := start_conflict(workers, target):
                    print(
                        json.dumps(
                            {"target": target, "state": "busy", "reason": reason}
                        )
                    )
                    return chat.DEFERRED
                if service(workers[cfg["audio"]])["ActiveState"] not in chat.STOPPED:
                    return chat.DEFERRED
                active = gpu_workers(workers)
                if active and not parking.can_restore_with(
                    cfg, active, req.get("retain")
                ):
                    return chat.DEFERRED
                report = (
                    parking.restore(cfg, retained=True)
                    if active
                    else parking.restore(cfg)
                )
                if active and not report:
                    return chat.DEFERRED
                if report:
                    print(json.dumps(report))
                    return 0
        return chat.on_host(
            backend,
            contract,
            profiles,
            target,
            req.get("start_service", True),
            req.get("if_free", False),
            host=host_control,
        )
    worker = workers[target]
    with host_control.gpu_model_lock() as runtime:
        ctl = backend.Controller(contract)
        lock = ctl.lock()
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            adapters = chat.adapters_for(backend, ctl, profiles, host=host_control)
            owner, states = chat.observe_backends(adapters)
            if worker["kind"] == "transcription":
                if (
                    action in ("start", "load")
                    and service(worker)["ActiveState"] in chat.STOPPED
                ):
                    peers = parking.peers(cfg, target)
                    if owner and owner in peers:
                        raise RuntimeError(
                            f"{owner} owns the R9700. Drain and unload it first."
                        )
                    if worker["gpu_policy"] == "shared":
                        if reason := worker_conflict(cfg, target):
                            print(
                                json.dumps(
                                    {
                                        "target": target,
                                        "state": "busy",
                                        "reason": reason,
                                    }
                                )
                            )
                            return chat.DEFERRED
                    else:
                        check_peers(peers, target)
                    return auxiliary(worker, action, started=True, device="gpu")
                verify_stop(worker, req)
                return auxiliary(worker, action)
            if action in ("stop", "unload"):
                if owner == target:
                    expected = req.get("expected_invocation")
                    if (
                        expected
                        and (states[target].service or {}).get("InvocationID")
                        != expected
                    ):
                        raise RuntimeError(
                            "Chat invocation changed before automatic handover"
                        )
                    if (
                        req.get("suspend")
                        and target == cfg["gpu"]["fleet"]
                        and parking.suspend(adapters[target], states[target])
                    ):
                        print(
                            json.dumps(
                                {
                                    "target": target,
                                    "suspended": True,
                                    "invocation": expected,
                                }
                            )
                        )
                        return 0
                    adapters[target].stop(runtime, states[target])
                    if target == cfg["gpu"]["fleet"]:
                        parking.receipt().unlink(missing_ok=True)
                print(json.dumps({"target": target, "stopped": owner == target}))
            elif action == "flush" and target == owner == legacy:
                row = ctl.inspect()
                if (
                    not row
                    or row["Id"] != states[target].identity
                    or ctl.signal_sent(row["Id"])
                ):
                    raise RuntimeError("Worker changed during flush")
                ctl.set_admission(row, admit=False)
                try:
                    count = ctl.flush_tails(
                        row, deadline=time.monotonic() + chat.STOP_SECONDS
                    )
                finally:
                    if ctl.same_instance(row):
                        ctl.set_admission(row, admit=True)
                print(json.dumps({"target": target, "flushed_chats": count}))
            else:
                raise ValueError("Standalone flush requires a running Qwen3.8 worker")
        finally:
            os.close(lock)
    return 0


def unit_command(worker, action):
    command = {"start": "start", "load": "start", "stop": "stop", "unload": "stop"}[
        action
    ]
    result = chat.command("systemctl", "--user", command, worker["unit"], timeout=180)
    if result.returncode:
        raise RuntimeError(f"{worker['unit']} {command} failed")


def auxiliary(worker, action, **details):
    unit_command(worker, action)
    print(json.dumps({**service(worker), **details}))
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    try:
        request = (
            {"action": sys.argv[1], "target": sys.argv[2]}
            if len(sys.argv) > 1
            else json.load(sys.stdin)
        )
        sys.exit(run(request, json.loads(CONFIG.read_text())))
    except chat.ERRORS as error:
        print(str(error)[:512], file=sys.stderr)
        sys.exit(2)
