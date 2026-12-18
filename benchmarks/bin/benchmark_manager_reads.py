"""Read-only checks through the desktop SSH tunnel. Report median and maximum latency in milliseconds."""

import http.client
import time
import statistics


def measure(path, interval=0.04, warmup=1):
    times = []
    connection = http.client.HTTPConnection("127.0.0.1", 18000, timeout=5)
    try:
        for _ in range(12 + warmup):
            time.sleep(interval)
            start = time.monotonic()
            connection.request("GET", "/v1/manager/" + path)
            response = connection.getresponse()
            response.read()
            if response.status != 200:
                raise RuntimeError(f"{path} failed with HTTP {response.status}")
            times.append((time.monotonic() - start) * 1000)
    finally:
        connection.close()
    times = times[warmup:]
    print(
        path,
        f"gap={interval * 1000:.0f}ms median={statistics.median(times):.2f}ms max={max(times):.2f}ms",
    )


if __name__ == "__main__":
    for route in (
        "workers",
        "workers/qwen4",
        "workers/minilm",
        "telemetry?detail=workers",
    ):
        measure(route)
    measure("workers", 0.32, 0)
