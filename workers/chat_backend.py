"""aimgr chat adapters, admission and GPU handoff protocol."""

from __future__ import annotations

import fcntl
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlencode

GPU_USED = Path("/sys/bus/pci/devices/0000:0d:00.0/mem_info_vram_used")
CURRENT_PROBE_SECONDS = 3
CURRENT_SSH_SECONDS = 4
STOP_SECONDS = 150
START_SECONDS = 900
FLEET_READY_SECONDS = 240
STOPPED = {"inactive", "failed"}
INVOCATION_ID = re.compile(r"[0-9a-f]{32}\Z")
CONTAINER_ID = re.compile(r"[0-9a-f]{64}\Z")
DEFERRED = 75
GPU_BUSY = 76
ERRORS = (
    ImportError,
    OSError,
    ValueError,
    KeyError,
    TypeError,
    RuntimeError,
    subprocess.SubprocessError,
)


class StartupDeferred(RuntimeError):
    def __init__(self, reason, message, status=DEFERRED):
        super().__init__(message)
        self.reason = reason
        self.status = status


class ControllerLockBusy(RuntimeError):
    """Another operation owns the legacy controller lock."""


class FleetRequestError(ValueError):
    def __init__(self, path, status):
        super().__init__(f"invalid response from {path} (HTTP {status})")
        self.status = status


class BackendState(NamedTuple):
    identity: str | None
    service: dict | None = None

    @property
    def present(self):
        return bool(
            self.identity or self.service and self.service["ActiveState"] not in STOPPED
        )


def command(*args, timeout=5):
    return subprocess.run(
        args, capture_output=True, text=True, timeout=timeout, check=False
    )


def wait_for(check, deadline, message):
    delay = 0.05
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(min(delay, max(0, deadline - time.monotonic())))
        delay = min(0.5, delay * 2)
    raise TimeoutError(message)


def gpu_is_free(host):
    used = host.resource_number(GPU_USED, 2**53 - 1)
    if used is None:
        raise RuntimeError("cannot verify R9700 VRAM usage")
    return used < 2 * 1024**3


def wait_for_gpu(host):
    wait_for(
        lambda: gpu_is_free(host),
        time.monotonic() + 15,
        "R9700 still has at least 2 GiB in use",
    )


def signal_once(runtime, model, invocation, container):
    # Record the intent before TERM. Retrying an uncertain delivery could interrupt a
    # snapshot drain because Radiance resets its signal handler on first delivery.
    marker = runtime / f"aimgr-{model}-term"
    staging = runtime / f".{marker.name}-{uuid.uuid4().hex}"
    try:
        with staging.open("x", encoding="ascii") as stream:
            stream.write(invocation)
        staging.replace(marker)
    finally:
        staging.unlink(missing_ok=True)
    result = command("podman", "kill", "--signal", "TERM", container, timeout=10)
    if (
        result.returncode
        and command("podman", "container", "exists", container).returncode != 1
    ):
        raise RuntimeError(f"could not confirm delivery of {model} graceful shutdown")


def signal_sent(runtime, model, invocation):
    try:
        return (runtime / f"aimgr-{model}-term").read_text(
            encoding="ascii"
        ) == invocation
    except FileNotFoundError:
        return False


class LegacyBackend:
    def __init__(self, name, profile, controller):
        self.name = name
        self.profile = profile
        self.label = profile["label"]
        self.controller = controller

    def observe(self):
        service = self.controller.service_state()
        row = self.controller.inspect()
        if row is None:
            return BackendState(None, service)
        if not isinstance(row, dict) or type(row["State"]["Running"]) is not bool:
            raise ValueError(f"invalid {self.label} container state")
        if not self.controller.matches(row) or not CONTAINER_ID.fullmatch(row["Id"]):
            raise RuntimeError(
                f"{self.label} container differs from the pinned deployment"
            )
        return BackendState(row["Id"] if row["State"]["Running"] else None, service)

    def resident(self, runtime, state):
        if (
            not state.identity
            or self.controller.signal_sent(state.identity)
            or not self.controller.ready()
        ):
            raise RuntimeError(f"cannot verify the ready {self.label} backend")
        return True

    def check_existing(self, runtime, state, *, if_free):
        if not state.identity or self.controller.signal_sent(state.identity):
            message = f"{self.label} graceful shutdown is still draining"
            if if_free:
                raise StartupDeferred("backend-transition", message)
            raise RuntimeError(message)

    def action(self, action, run):
        self.controller.record(
            id=uuid.uuid4().hex,
            action=action,
            status="pending",
            stage="Starting operation",
            error=None,
            log_path=None,
            flushed_chats=None,
        )
        try:
            run()
        except ERRORS as error:
            self.controller.record(
                status="failed", stage="Operation failed", error=str(error)[:512]
            )
            raise
        self.controller.record(
            status="complete",
            stage="Backend ready" if action == "start" else "Backend stopped",
        )

    def stop(self, runtime, state):
        identity = state.identity

        def stop():
            deadline = time.monotonic() + STOP_SECONDS
            row = self.controller.inspect()
            if (
                row is None
                or row["Id"] != identity
                or not row["State"]["Running"]
                or not self.controller.matches(row)
            ):
                raise RuntimeError(f"{self.label} changed during hand-off")
            self.controller.begin_shutdown(row, deadline)
            wait_for(
                lambda: not self.observe().present,
                deadline,
                f"{self.label} graceful shutdown is still draining",
            )

        self.action("stop", stop)

    def validate_start(self, state):
        if state.service and (
            state.service.get("LoadState") != "loaded"
            or state.service.get("Restart") != "no"
        ):
            raise RuntimeError(
                f"{self.label} service is missing or allows automatic restart"
            )
        self.controller.verify_release()

    def start(self, runtime, *, if_free=False):
        self.action(
            "start",
            lambda: self.controller.start(
                time.monotonic() + START_SECONDS, gpu_lock_held=True
            ),
        )

    def cleanup_failed_start(self, runtime):
        state = self.observe()
        if state.present:
            self.stop(runtime, state)
        process = self.controller.launch_process
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=10)


class FleetBackend:
    def __init__(self, name, profile, host):
        self.name = name
        self.profile = profile
        self.label = profile["label"]
        self.host = host
        self.started_invocation = None

    def service(self):
        return self.host.managed_service_state(self.profile["unit"], self.label)

    def identity(self):
        output = self.host.inspect_container(
            self.profile["container"],
            self.label,
            "--format",
            "{{.Id}} {{.Image}} {{.State.Running}}",
        )
        if output is None:
            return None
        match = re.fullmatch(
            r"([0-9a-f]{64}) (?:sha256:)?([0-9a-f]{64}) (true|false)",
            output.strip(),
        )
        if not match or match[2] != self.profile["image"]:
            raise RuntimeError(
                f"{self.label} container differs from the pinned deployment"
            )
        return match[1] if match[3] == "true" else None

    def observe(self):
        return BackendState(self.identity(), self.service())

    def request(self, path, *, status=200, payload=None, timeout=3):
        connection = http.client.HTTPConnection(
            "127.0.0.1", self.profile["port"], timeout=timeout
        )
        try:
            if payload is None:
                connection.request("GET", path)
            else:
                connection.request(
                    "POST",
                    path,
                    json.dumps(payload),
                    {"Content-Type": "application/json"},
                )
            response = connection.getresponse()
            payload = response.read(65537)
            if response.status != status or len(payload) > 65536:
                raise FleetRequestError(path, response.status)
            return payload
        finally:
            connection.close()

    def fleet(self):
        # Fleet leases include requests queued for a cold model and replies
        # draining at the frontend. Reading this endpoint cannot load a model.
        try:
            rows = json.loads(self.request("/admin/fleet"))["models"]
            (row,) = (
                entry for entry in rows if entry.get("id") == self.profile["model"]
            )
            if any(
                type(row[key]) is not int or row[key] < 0
                for key in ("in_flight", "waiting")
            ):
                raise ValueError("invalid fleet request counts")
            return row
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            http.client.HTTPException,
        ):
            raise RuntimeError(
                f"cannot determine current {self.label} fleet status"
            ) from None

    def idle(self):
        row = self.fleet()
        if (
            row["in_flight"]
            or row["waiting"]
            or row.get("doing")
            or row.get("state") not in {"resident", "cold", "parked", "failed"}
        ):
            raise RuntimeError(
                f"{self.label} has active or queued work. Wait for it to finish before switching."
            )

    def set_admission(self, token, *, admit):
        model = self.profile["model"]
        path = "/v1/chat/admission?" + urlencode({"model": model})
        try:
            reply = json.loads(
                self.request(path, payload={"token": token, "admit": admit})
            )
        except FleetRequestError as error:
            if error.status == 409:
                raise RuntimeError(
                    f"{self.label} has an outstanding answer, request or handoff"
                ) from None
            raise RuntimeError(
                f"{self.label} did not acknowledge admission control"
            ) from error
        if (
            not isinstance(reply, dict)
            or reply.get("model") != model
            or reply.get("token") != token
            or reply.get("admit") is not admit
        ):
            raise RuntimeError(f"{self.label} returned an invalid admission receipt")

    def resident(self, runtime, state):
        service = state.service
        invocation = service.get("InvocationID", "")
        if (
            service["ActiveState"] != "active"
            or service.get("LoadState") != "loaded"
            or service.get("Restart") != "no"
            or not INVOCATION_ID.fullmatch(invocation)
            or not state.identity
            or signal_sent(runtime, self.name, invocation)
        ):
            raise RuntimeError(f"cannot verify the active {self.label} service")
        row = self.fleet()
        if row.get("state") == "resident":
            return True
        if (
            row.get("state") not in {"cold", "parked"}
            or row["in_flight"]
            or row["waiting"]
            or row.get("doing")
        ):
            raise RuntimeError(f"{self.label} fleet residency is changing or unknown")
        return False

    def check_existing(self, runtime, state, *, if_free):
        service = state.service
        invocation = service.get("InvocationID", "")
        accepted = (
            {"active", "activating", "reloading"}
            if if_free
            else {"active", "activating"}
        )
        if (
            service["ActiveState"] not in accepted
            or service.get("LoadState") != "loaded"
            or service.get("Restart") != "no"
            or not INVOCATION_ID.fullmatch(invocation)
            or signal_sent(runtime, self.name, invocation)
        ):
            message = f"{self.label} service is changing state. Retry after it settles."
            if if_free:
                raise StartupDeferred("backend-transition", message)
            raise RuntimeError(message)
        return invocation

    def stop(self, runtime, state):
        service = state.service
        invocation = service.get("InvocationID", "")
        if (
            not INVOCATION_ID.fullmatch(invocation)
            or service.get("LoadState") != "loaded"
            or service.get("Restart") != "no"
        ):
            raise RuntimeError(
                f"cannot confirm the managed {self.label} service invocation"
            )
        if not signal_sent(runtime, self.name, invocation):
            if service["ActiveState"] != "active" or state.identity is None:
                raise RuntimeError(
                    f"{self.label} service is changing state. Retry after it settles."
                )
            self.idle()
            try:
                self.set_admission(invocation, admit=False)
                if self.observe() != state:
                    raise RuntimeError(f"{self.label} changed during hand-off")
                signal_once(runtime, self.name, invocation, state.identity)
            except ERRORS as error:
                if (
                    not signal_sent(runtime, self.name, invocation)
                    and self.observe() == state
                ):
                    try:
                        self.set_admission(invocation, admit=True)
                    except ERRORS as resume_error:
                        error.add_note(
                            f"Admission could not be reopened: {resume_error}"
                        )
                raise
        wait_for(
            lambda: not self.observe().present,
            time.monotonic() + STOP_SECONDS,
            f"{self.label} graceful shutdown is still draining",
        )

    def validate_start(self, state):
        if state.service.get("LoadState") != "loaded":
            raise RuntimeError(f"{self.label} service is not installed")
        if state.service.get("Restart") != "no":
            raise RuntimeError(
                f"{self.label} service does not disable automatic restart"
            )

    def wait_ready(self, runtime, invocation):
        def ready():
            state = self.observe()
            if self.check_existing(runtime, state, if_free=False) != invocation:
                raise RuntimeError(f"{self.label} service changed during startup")
            if state.service["ActiveState"] != "active" or state.identity is None:
                return False
            try:
                try:
                    self.request("/health")
                except ValueError:
                    # A cold or parked worker can admit the first request and load on demand.
                    model = self.profile["model"]
                    path = "/health?" + urlencode({"model": model})
                    report = json.loads(self.request(path, status=503))
                    if (
                        not isinstance(report, dict)
                        or report.get("model") != model
                        or report.get("status") not in ("cold", "parked")
                    ):
                        return False
                models = json.loads(self.request("/v1/models"))["data"]
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                http.client.HTTPException,
            ):
                return False
            if (
                not isinstance(models, list)
                or len(models) != 1
                or not isinstance(models[0], dict)
                or (models[0].get("id") != self.profile["model"])
            ):
                raise RuntimeError(
                    f"{self.label} endpoint does not advertise {self.profile['model']}"
                )
            context = self.profile.get("contextWindow")
            if context is not None and models[0].get("max_model_len") != context:
                raise RuntimeError(
                    f"{self.label} endpoint does not advertise {context} context tokens"
                )
            if self.profile.get("release"):
                path = "/v1/chat/scheduling?" + urlencode(
                    {"model": self.profile["model"]}
                )
                try:
                    capability = json.loads(self.request(path))
                except (OSError, ValueError, http.client.HTTPException):
                    return False
                if not isinstance(capability, dict) or (
                    capability.get("schema") != "urn:qwen-r9700:chat-scheduling:v1"
                    or type(capability.get("max_priority")) is not int
                    or capability["max_priority"] not in (1, 2)
                    or capability.get("tool_grace_seconds") != 2
                ):
                    raise RuntimeError(
                        f"{self.label} endpoint did not confirm answer scheduling"
                    )
            if self.observe() != state:
                raise RuntimeError(f"{self.label} service changed during startup")
            return True

        wait_for(
            ready,
            time.monotonic() + FLEET_READY_SECONDS,
            f"{self.label} service did not become ready",
        )

    def start(self, runtime, *, if_free=False):
        result = command(
            "systemctl", "--user", "start", self.profile["unit"], timeout=30
        )
        if result.returncode:
            raise RuntimeError(f"{self.label} service failed to start")
        invocation = self.check_existing(
            runtime, BackendState(None, self.service()), if_free=False
        )
        self.started_invocation = invocation
        if not if_free:
            self.wait_ready(runtime, invocation)
        return invocation

    def cleanup_failed_start(self, runtime):
        state = self.observe()
        if not state.present:
            return
        if (
            not self.started_invocation
            or state.service.get("InvocationID") != self.started_invocation
        ):
            raise RuntimeError(
                f"could not verify ownership of the starting {self.label} service"
            )
        if state.identity:
            self.stop(runtime, state)
        else:
            # Cancel the exact startup if it has not created a worker.
            if self.observe() != state:
                raise RuntimeError(
                    f"{self.label} service changed before it could be stopped"
                )
            result = command(
                "systemctl", "--user", "stop", self.profile["unit"], timeout=30
            )
            if result.returncode:
                raise RuntimeError(f"{self.label} service failed to stop")
            wait_for(
                lambda: not self.observe().present,
                time.monotonic() + STOP_SECONDS,
                f"{self.label} startup is still stopping",
            )


def adapters_for(backend, controller, profiles, *, host=None):
    # Older SSH callers provided both interfaces on the same module.
    host = backend if host is None else host
    return {
        name: (
            LegacyBackend(name, profile, controller)
            if profile["adapter"] == backend.LEGACY_ADAPTER
            else FleetBackend(name, profile, host)
        )
        for name, profile in profiles.items()
    }


def observe_backends(adapters, *, if_free=False):
    states = {name: adapter.observe() for name, adapter in adapters.items()}
    for name, state in states.items():
        if state.identity and state.service and state.service["ActiveState"] in STOPPED:
            message = f"{adapters[name].label} container is running outside its service"
            if if_free:
                raise StartupDeferred(f"unmanaged-{name}", message)
            raise RuntimeError(message)
    present = [name for name, state in states.items() if state.present]
    if len(present) > 1:
        labels = ", ".join(adapters[name].label for name in present)
        raise RuntimeError(
            f"multiple chat backends are present ({labels}). Resolve GPU ownership before switching."
        )
    return (present[0] if present else None), states


def current_backend(host, runtime, adapters):
    configured, states = observe_backends(adapters)
    report = {"backend": None, "configured_backend": configured}
    if configured:
        adapter = adapters[configured]
        if adapter.resident(runtime, states[configured]):
            report["backend"] = configured
        if "model" in adapter.profile:
            report["model"] = {
                "provider": adapter.profile["provider"],
                "modelId": adapter.profile["model"],
            }
    if not report["backend"] and not gpu_is_free(host):
        raise RuntimeError(
            "R9700 has at least 2 GiB in use without a verified resident model"
        )
    return report


def current_on_host(backend, contract, profiles, *, host=None):
    host = backend if host is None else host

    def timed_out(_signal, _frame):
        raise TimeoutError("GPU ownership probe timed out")

    previous_handler = signal.signal(signal.SIGALRM, timed_out)
    signal.alarm(CURRENT_PROBE_SECONDS)
    try:
        with host.gpu_model_lock(read_only=True) as runtime:
            controller = backend.Controller(contract, read_only=True)
            report = current_backend(
                host, runtime, adapters_for(backend, controller, profiles, host=host)
            )
    except ERRORS as error:
        print(f"GPU ownership probe failed: {error}", file=sys.stderr)
        return 2
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
    print(json.dumps(report))
    return 0


def handoff(host, runtime, adapters, target, start_service, *, if_free=False):
    previous, states = observe_backends(adapters, if_free=if_free)
    destination = adapters[target]
    owner = adapters.get(previous)
    invocation = None
    if if_free:
        if owner:
            invocation = owner.check_existing(runtime, states[previous], if_free=True)
            if previous != target:
                raise StartupDeferred(
                    f"{previous}-active", f"{owner.label} owns the R9700."
                )
        elif not gpu_is_free(host):
            raise StartupDeferred(
                "gpu-busy", "R9700 still has at least 2 GiB in use.", GPU_BUSY
            )

    report = {"target": target, "stopped": False, "invocation_id": None}
    if owner is destination:
        if isinstance(owner, FleetBackend):
            if if_free:
                return {
                    **report,
                    "state": "starting",
                    "active_invocation_id": invocation,
                }
            invocation = owner.check_existing(runtime, states[previous], if_free=False)
            if start_service:
                owner.wait_ready(runtime, invocation)
                report["active_invocation_id"] = invocation
            return report
        if not if_free:
            owner.check_existing(runtime, states[previous], if_free=False)
        owner.start(runtime, if_free=if_free)
        return report

    should_start = start_service or isinstance(destination, LegacyBackend)
    if should_start:
        destination.validate_start(states[target])
    if owner:
        owner.stop(runtime, states[previous])
        report.update(stopped=True, previous_backend=previous)

    try:
        if not if_free:
            wait_for_gpu(host)
        if should_start:
            report["invocation_id"] = destination.start(runtime, if_free=if_free)
    except ERRORS as error:
        if owner is None:
            if isinstance(destination, FleetBackend) and destination.started_invocation:
                try:
                    destination.cleanup_failed_start(runtime)
                except ERRORS as cleanup_error:
                    raise RuntimeError(
                        f"{error}. Could not stop {destination.label}: {cleanup_error}"
                    ) from None
            raise
        try:
            destination.cleanup_failed_start(runtime)
            remaining, _ = observe_backends(adapters)
            if remaining:
                raise RuntimeError(f"{adapters[remaining].label} is still running")
            wait_for_gpu(host)
            owner.start(runtime)
        except ERRORS as rollback_error:
            raise RuntimeError(
                f"{error}. Could not restore {owner.label}: {rollback_error}"
            ) from None
        raise RuntimeError(f"{error}. Restored {owner.label}.") from None
    if if_free and isinstance(destination, FleetBackend):
        return {
            **report,
            "state": "starting",
            "active_invocation_id": report["invocation_id"],
        }
    return report


def on_host(
    backend, contract, profiles, target, start_service, if_free=False, *, host=None
):
    host = backend if host is None else host
    os.umask(0o077)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with host.gpu_model_lock() as runtime:
            controller = backend.Controller(contract)
            lock = controller.lock()
            try:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise ControllerLockBusy(
                        "another legacy backend operation is in progress"
                    ) from None
                adapters = adapters_for(backend, controller, profiles, host=host)
                report = handoff(
                    host, runtime, adapters, target, start_service, if_free=if_free
                )
            finally:
                os.close(lock)
    except StartupDeferred as error:
        print(f"Backend startup deferred: {error}", file=sys.stderr)
        print(json.dumps({"target": target, "state": "busy", "reason": error.reason}))
        return error.status
    except ERRORS as error:
        if if_free and isinstance(error, (host.GpuModelLockBusy, ControllerLockBusy)):
            print(f"Backend startup deferred: {error}", file=sys.stderr)
            print(
                json.dumps(
                    {
                        "target": target,
                        "state": "busy",
                        "reason": "operation-in-progress",
                    }
                )
            )
            return DEFERRED
        print(
            f"Model {'startup' if if_free else 'hand-off'} failed: {error}",
            file=sys.stderr,
        )
        return 2
    print(json.dumps(report))
    return 0
