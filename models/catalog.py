"""Model metadata is independent of the service used to run it."""

from api_routes import WORKLOADS


def catalogue(workers, identities, definitions=None):
    result = {}
    for name, worker in workers.items():
        model = worker["model"]
        identity = identities.get(name, {})
        row = result.setdefault(
            model,
            dict(
                id=model,
                kind=worker["kind"],
                workers=[],
                **(definitions or {}).get(model, {}),
            ),
        )
        row["workers"].append(
            dict(
                id=name,
                engine=identity.get("engine_version"),
                build=identity.get("build"),
                revision=identity.get("model_revision"),
                devices=["cpu", "gpu"]
                if worker.get("device") == "auto"
                else [worker.get("device")],
                budget_mib=worker.get("budget_mib"),
                placement=worker.get("gpu_policy"),
                routes=sorted(p for p, n in WORKLOADS.items() if name == n),
            )
        )
    return result
