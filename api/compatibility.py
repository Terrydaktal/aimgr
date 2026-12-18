"""Check the minimum method/path contract for each application."""

import json
from pathlib import Path

from api.routes import routes


def contracts():
    required = json.loads(
        Path(__file__).with_name("schemas").joinpath("clients.json").read_text()
    )
    for client, methods in required.items():
        for method, paths in methods.items():
            for path in paths:
                yield client, method, path
                if path.startswith(
                    ("/v1/images/clip/", "/v1/images/face/", "/v1/images/ocr/")
                ):
                    yield client, method, path + "/batch"


def verify(workers):
    enabled = set(routes(workers))
    for client, method, path in contracts():
        if (method, path) not in enabled:
            raise ValueError(f"Missing {client} endpoint {method} {path}")
