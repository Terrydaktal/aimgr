"""Export OpenAPI or a client-specific subset from the same route inventory as the gateway."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in (".", "gateway", "scheduler", "api")]
from api.compatibility import contracts, verify
from contracts import spec
import registry


def export(workers, client=None):
    verify(workers)
    doc = spec(workers)
    if client:
        required = {(m, p) for c, m, p in contracts() if c == client}
        if not required:
            raise ValueError("Unknown client")
        selected = {}
        for method, path in sorted(required):
            selected.setdefault(path, {})[method.lower()] = doc["paths"][path][
                method.lower()
            ]
        doc["paths"] = selected
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", choices=sorted({c for c, _, _ in contracts()}))
    args = parser.parse_args()
    print(
        json.dumps(
            export(registry.generate()["workers"], args.client),
            indent=2,
            sort_keys=True,
        )
    )
