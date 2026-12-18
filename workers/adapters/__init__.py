"""Worker protocols. Expose one state vocabulary and shared lifecycle capabilities."""


class Worker:
    flush = False
    probe_path = "/health"

    def __init__(self, name, spec):
        self.name = name
        self.spec = spec

    def capabilities(self):
        return {
            "devices": ["cpu", "gpu"]
            if "gpu_unit" in self.spec and not self.spec.get("cpu_only")
            else [self.spec["device"]],
            "automatic_start": "idle_seconds" in self.spec,
            "flush": self.flush,
            "gpu_policy": self.spec.get("gpu_policy"),
        }

    async def probe(self, manager, result, execute):
        async with manager.http.get(
            manager.url(self.name) + self.probe_path, allow_redirects=False
        ) as response:
            if response.status != 200:
                return "loading"
            return self.read(await response.json(content_type=None), result)

    def read(self, info, result):
        raise NotImplementedError


class Legacy(Worker):
    flush = True

    async def probe(self, manager, result, execute):
        receipt = await execute(
            {"action": "legacy", "operation": "status", "target": self.name}
        )
        status = receipt["report"]
        if not status or not status["pinned"]:
            raise ValueError("Unverified engine identity")
        stage = (status.get("operation") or {}).get("stage")
        result.update(
            in_flight=status.get("active_requests"),
            waiting=status.get("queued_requests"),
        )
        if stage and status["busy"]:
            result["stage"] = stage
            if stage == "Warming backend":
                return "warming"
        return {
            "starting": "loading",
            "stopping": "unloading",
            "unavailable": "unreachable",
            "idle": "ready",
            "running": "ready",
            "generating": "generating",
        }.get(status["state"], "starting")


class Fleet(Worker):
    probe_path = "/admin/fleet"

    def read(self, info, result):
        (row,) = (m for m in info["models"] if m["id"] == self.spec["model"])
        result.update(in_flight=row["in_flight"], waiting=row["waiting"])
        if row["in_flight"] or row["waiting"]:
            return "generating"
        state = row["state"]
        if state not in ("cold", "parked", "resident", "failed"):
            result["stage"] = state
        return {
            "cold": "unloaded",
            "parked": "suspended",
            "resident": "ready",
            "failed": "failed",
        }.get(state, "loading")


class PythonWorker(Worker):
    def read(self, info, result):
        actual = "gpu" if result["unit"] == self.spec["gpu_unit"] else "cpu"
        if info.get("model") != self.spec["model"] or info.get("device") != actual:
            raise ValueError("Unexpected worker endpoint")
        for field in (
            "device",
            "runtime",
            "architecture",
            "rgb_packet",
            "engine_version",
            "build",
            "model_revision",
            "loading_ms",
            "config_fingerprint",
            "hip",
            "allocated_bytes",
            "peak_reserved_bytes",
        ):
            if field in info:
                result[field] = info[field]
        return "generating" if info.get("busy") else "ready"


class Whisper(Worker):
    def read(self, info, result):
        if info["gpu_busy"]:
            return "generating"
        return "ready" if info["loaded"] else "unloaded"


TYPES = {
    "radiance-legacy": Legacy,
    "systemd-fleet": Fleet,
    "python": PythonWorker,
    "whisper": Whisper,
}
