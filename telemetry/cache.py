"""Share one event-driven vLLM probe across all local telemetry subscribers."""

import asyncio
import json
import logging
import math
import sys
import time
from pathlib import Path

LOG = logging.getLogger(__name__)


def has_live_status(scheduler, coverage, now):
    # A cached namespace can continue producing new disk inventory timestamps
    # after vLLM exits. Only scheduler activity or verified live residency counts.
    if coverage and coverage.get("live") is True:
        return True
    updated = (scheduler or {}).get("updated_at")
    return (
        type(updated) in (float, int)
        and math.isfinite(updated)
        and abs(now - updated) <= 10
    )


async def observe(contract, publish):
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-u",
        str(Path(__file__).resolve().parents[1] / "engines/radiance_cache_residency.py"),
        "0.5",
        contract["cache_root"],
        "auto",
        "--container",
        contract["container"],
        "--detailed-phases",
        "--reuse-preview",
        stdout=asyncio.subprocess.PIPE,
        limit=768 * 1024,
    )
    try:
        while line := await process.stdout.readline():
            try:
                fields = [json.loads(item) for item in line.split(b"\t")]
                if len(fields) != 7 or any(
                    x is not None and not isinstance(x, dict) for x in fields
                ):
                    continue
                # The worker leaves its final status files in tmpfs after shutdown.
                if not has_live_status(fields[0], fields[-1], time.time()):
                    publish("cache", None)
                    continue
                publish(
                    "cache",
                    dict(
                        zip(
                            (
                                "scheduler",
                                "worker",
                                "legacy",
                                "v2",
                                "phases",
                                "detailed",
                                "coverage",
                            ),
                            fields,
                            strict=True,
                        )
                    ),
                )
            except (ValueError, OverflowError, RecursionError):
                LOG.warning("Invalid cache event")
    finally:
        if process.returncode is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(process.communicate(), 3)
        except TimeoutError:
            process.kill()
            await process.communicate()
