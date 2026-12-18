"""Mixed contention benchmark. Simulate service time, run the real admission policy."""

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scheduler"))
from policy import Policy

# Ordered arrival while the GPU is occupied. Service times are synthetic.
TRACE = [
    ("background", "iris", 0.005),
    ("maintenance", "other", 0.006),
    ("background", "tgbackman", 0.008),
    ("user", "diarise", 0.004),
    ("interactive", "other", 0.002),
    ("background", "iris", 0.005),
    ("interactive", "iris", 0.002),
    ("user", "other", 0.004),
]


async def burst(fifo):
    lane = asyncio.Lock()
    policy = Policy()
    await lane.acquire()
    samples = []

    async def submit(kind, client, duration):
        start = time.monotonic()
        claim = (
            lane
            if fifo
            else policy.slot(lane, kind, client, start + 2, None, "test", {})
        )
        async with claim:
            samples.append((kind, (time.monotonic() - start) * 1000))
            await asyncio.sleep(duration)

    tasks = [asyncio.create_task(submit(*job)) for job in TRACE]
    await asyncio.sleep(0.002)
    lane.release()
    policy.notify()
    await asyncio.wait_for(asyncio.gather(*tasks), 2)
    assert len(samples) == len(TRACE) and not any(policy.waiters.values())
    return samples


async def run():
    data = {"fifo": [], "policy": []}
    for i in range(20):
        for key in list(data) if i % 2 else reversed(data):
            data[key].extend(await burst(key == "fifo"))
    for key, rows in data.items():
        result = {}
        for kind in sorted({k for k, _ in rows}):
            times = [ms for k, ms in rows if k == kind]
            result[kind] = {
                "count": len(times),
                "median_wait_ms": round(statistics.median(times), 2),
                "max_wait_ms": round(max(times), 2),
            }
        print(key, json.dumps(result))


if __name__ == "__main__":
    asyncio.run(run())
