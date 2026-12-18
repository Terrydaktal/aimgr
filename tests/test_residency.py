import asyncio


def test_history_with_zero_cache_hits(tmp_path):
    from telemetry.operations import Operations

    op = Operations()
    op.path = tmp_path / "history.sqlite"
    counts = {
        "prefix_hit_rate_samples": 2,
        "prefix_hit_rate_sum": 0,
        "draft_accept_samples": 2,
        "draft_accept_sum": 0,
    }
    asyncio.run(op.flush({"engine": {"qwen4": counts}}))
    row = op.summary(["qwen4"])["qwen4"]["engine"]
    assert row["prefix_hit_rate"] == row["draft_accept"] == 0
    counts.update(prefix_hit_rate_samples=3, prefix_hit_rate_sum=1)
    asyncio.run(op.flush({"engine": {"qwen4": counts}}))
    assert op.summary(["qwen4"])["qwen4"]["engine"]["prefix_hit_rate"] == 0.33
