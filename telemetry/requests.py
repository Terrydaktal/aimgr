"""Request counters contain no model input, response text or session ID."""

import time


def counters():
    return dict(
        requests=0,
        active=0,
        errors=0,
        cancelled=0,
        bytes=0,
        queued=0,
        timeouts=0,
        rejected=0,
        last_request=None,
        last_wait_ms=None,
        last_elapsed_ms=None,
        last_first_byte_ms=None,
        last_status=None,
    )


def finish(stats, started, first, code):
    stats["active"] -= 1
    stats["last_status"] = code
    stats["last_elapsed_ms"] = round(1000 * (time.monotonic() - started), 2)
    stats["last_first_byte_ms"] = (
        None if first is None else round(1000 * (first - started), 2)
    )
    return stats["last_elapsed_ms"]
