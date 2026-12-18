"""Generate discovery, OpenAPI paths and the client inventory from live routes."""

import re
from api_routes import (
    public_routes,
    LEGACY,
    NATIVE,
    CHAT,
    AUDIO,
    WORKLOADS,
    WORKER_ACTIONS,
)
from policy import CLASSES


def spec(workers):
    doc = {"openapi": "3.1.0", "info": {"title": "aimgr", "version": "1"}, "paths": {}}
    for method, path in public_routes(workers):
        name = path.split("/")[2]
        params = [
            dict(name=k, **{"in": "path"}, required=True, schema={"type": "string"})
            for k in re.findall(r"{(\w+)}", path)
        ]
        if name == "chat" and path not in CHAT:
            params.append(
                dict(
                    name="model",
                    **{"in": "query"},
                    required=path.endswith(
                        ("/resume", "/flush", "/statistics", "/snapshots")
                    ),
                    schema={"type": "string"},
                )
            )
        if path in WORKLOADS or path in AUDIO or path in CHAT:
            for k, rule in {
                "X-Aimgr-Request-Id": {
                    "type": "string",
                    "pattern": "^[a-zA-Z0-9_.-]{1,64}$",
                },
                "X-Aimgr-Profile": {"enum": [*CLASSES, "bulk"]},
                "X-Aimgr-Deadline-Ms": {"type": "integer", "minimum": 1},
                "X-Aimgr-Reservation": {"type": "string"},
            }.items():
                params.append(dict(name=k, **{"in": "header"}, schema=rule))
        op = {
            "operationId": method.lower()
            + "_"
            + re.sub(r"[^a-zA-Z0-9]+", "_", path[4:]).strip("_"),
            "tags": [name],
            "parameters": params,
            "responses": {
                "2XX": {"description": "Success"},
                "default": {"description": "Rejected or unavailable"},
            },
        }
        if path in LEGACY:
            op["x-adapter"] = "radiance-legacy"
        if path in NATIVE:
            op["x-adapter"] = "systemd-fleet"
        if path.endswith("/priority"):
            op["deprecated"] = True
        if method == "POST" and not path.endswith(
            ("/cancel", "/release", "/resume", "/flush")
        ):
            binary = (
                path in AUDIO
                or path.endswith("/upload")
                or (name == "images" and not path.endswith("/batch"))
            )
            schema = {"type": "object"}
            if path.endswith("/reservations"):
                schema.update(
                    required=["worker"],
                    properties={
                        "worker": {"enum": sorted(workers)},
                        "seconds": {"type": "integer", "minimum": 1, "maximum": 30},
                    },
                    additionalProperties=False,
                )
            elif path in CHAT:
                schema.update(
                    required=["model"], properties={"model": {"type": "string"}}
                )
            elif path.endswith("/text/embed"):
                schema.update(
                    required=["texts"],
                    properties={
                        "texts": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "maxItems": 128,
                        }
                    },
                )
            elif path in WORKER_ACTIONS:
                schema.update(
                    properties={"mode": {"enum": ["worker", "legacy", "pinned"]}}
                )
            op["requestBody"] = {"content": {"application/json": {"schema": schema}}}
            if binary:
                op["requestBody"]["content"]["application/octet-stream"] = {
                    "schema": {"type": "string", "format": "binary"}
                }
        doc["paths"].setdefault(path, {})[method.lower()] = op
    return doc


def capabilities(workers):
    return {
        "api": 1,
        "worker_control": True,
        "routes": dict(
            (method, [p for m, p in public_routes(workers) if m == method])
            for method in ("GET", "POST")
        ),
        "profiles": CLASSES,
        "openapi": "/v1/manager/openapi.json",
        "cancellation": "queued",
        "events": "application/x-ndjson",
    }
