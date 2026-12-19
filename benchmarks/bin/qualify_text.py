"""Time uncached MiniLM requests through the local manager with idle workers."""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import time
from qualify_mixed import call, cosine, emit, idle, sample, timed

CONTROL = Path.home() / ".local/share/aimgr/current/control.py"


def control(**params):
    return json.loads(
        subprocess.check_output(
            [CONTROL, "request"],
            input=json.dumps(dict(target="minilm", **params)).encode(),
        )
    )


def query(count, length, seed):
    texts = [f"Test {seed} {i} " + ("example " * length) for i in range(count)]
    result = call("text/embed", json.dumps(dict(texts=texts)).encode())
    if result.get("cache_hits") or len(result["embeddings"]) != count:
        raise RuntimeError("Cached or incomplete result")
    return result["embeddings"]


def measure():
    refs = {}
    nonce = time.time_ns()
    for device in ("cpu", "gpu"):
        if not idle(sample()) or call("manager/workers/minilm")["state"] != "offline":
            raise SystemExit("Requires quiet manager and stopped MiniLM")
        row, load = timed(control, action="start", device=device, if_free=True)
        if not row.get("started") or not row.get("InvocationID"):
            raise RuntimeError("Did not start a dedicated worker")
        try:
            query(1, 1, nonce)
            if call("manager/workers/minilm")["device"] != device:
                raise RuntimeError("Wrong worker placement")
            for length in (8, 110):
                for n in (1, 4, 16, 64, 128):
                    if not idle(sample()):
                        raise RuntimeError("Other work arrived")
                    times = []
                    for i in range(5):
                        rows, elapsed = timed(
                            query, n, length, f"{nonce}-{length}-{n}-{i}"
                        )
                        times.append(elapsed * 1000)
                    ref = refs.setdefault((length, n), rows)
                    agreement = min(
                        cosine(a, b) for a, b in zip(rows, ref, strict=True)
                    )
                    if not agreement >= 0.999:
                        raise RuntimeError("CPU/GPU result disagreement")
                    emit(
                        device=device,
                        count=n,
                        length=length,
                        load_s=load,
                        median_ms=round(median(times), 3),
                        cosine=round(agreement, 6),
                    )
        finally:
            control(action="stop", expected_invocation=row["InvocationID"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        required=True,
        action="store_true",
        help="Start and stop a temporary MiniLM service on each device",
    )
    parser.parse_args()
    measure()
