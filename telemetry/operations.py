"""Content-free operational history. The gateway never waits on SQLite per request."""

import asyncio
import logging
import math
import sqlite3
import time
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from contextvars import ContextVar

current_job = ContextVar("current_job", default=None)


def quantile(values, fraction):
    if not values:
        return None
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


class Operations:
    def __init__(self, days=30):
        self.days = max(1, min(365, days))
        self.jobs = {}
        self.seq = 0
        self.recent = defaultdict(lambda: deque(maxlen=50))
        self.pending = deque(maxlen=4096)
        self.path = None
        self.previous = {}
        self.lock = asyncio.Lock()

    def record(self, name, app, outcome, elapsed=0, queue=0, frames=0, load=0):
        self.pending.append(
            (int(time.time()), name, app, outcome, elapsed, queue, frames, load)
        )
        if outcome == "success":
            self.recent[name].append(elapsed)

    @contextmanager
    def track(self, name, label):
        app = label if label in ("pi", "iris", "tgbackman", "diarise") else "other"
        self.seq += 1
        key = self.seq
        start = time.monotonic()
        job = self.jobs[key] = dict(
            worker=name, application=app, start=start, phase="queued"
        )
        try:
            token = current_job.set(job)
            yield job
        except asyncio.CancelledError:
            job["outcome"] = "cancelled"
            raise
        except TimeoutError:
            job["outcome"] = "timeout"
            raise
        finally:
            current_job.reset(token)
            self.jobs.pop(key)
            end = time.monotonic()
            ready = job.get("ready", end)
            self.record(
                name,
                app,
                job.get("outcome", "failed"),
                round(1000 * (end - ready)),
                round(1000 * (ready - start)),
                job.get("frames", 0),
                job.get("load", 0),
            )

    def live(self, names):
        now = time.monotonic()
        rows = []
        for key, job in self.jobs.items():
            worker = job["worker"]
            if worker not in names:
                continue
            median = quantile(self.recent[worker], 0.5)
            eta = None
            if median and "ready" in job:
                eta = round(median / 1000 - (now - job["ready"]), 1)
                if eta <= 0:
                    eta = None
            rows.append(
                dict(
                    id=key,
                    worker=worker,
                    application=job["application"],
                    phase=job["phase"],
                    seconds=round(now - job["start"], 1),
                    estimated_remaining_seconds=eta,
                )
            )
        return rows

    def write(self, rows, usage):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=2)
        try:
            with db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS requests (stamp INTEGER, worker TEXT, app TEXT, outcome TEXT, ms INTEGER, queue INTEGER, frames INTEGER, load INTEGER)"
                )
                db.execute("CREATE INDEX IF NOT EXISTS stamp_idx ON requests(stamp)")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS usage (day INTEGER, app TEXT, worker TEXT, metric TEXT, value REAL, PRIMARY KEY(day,app,worker,metric))"
                )
                db.executemany("INSERT INTO requests VALUES (?,?,?,?,?,?,?,?)", rows)
                day = int(time.time() // 86400)
                db.executemany(
                    """INSERT INTO usage VALUES (?,?,?,?,?) ON CONFLICT DO UPDATE SET
                     value=CASE WHEN metric='peak_worker_vram_bytes' THEN max(value,excluded.value)
                     ELSE value + excluded.value END""",
                    [(day, app, w, k, v) for (app, w, k), v in usage.items()],
                )
                db.execute(
                    "DELETE FROM requests WHERE stamp < ?",
                    (int(time.time()) - 86400 * self.days,),
                )
                db.execute(
                    "DELETE FROM requests WHERE rowid <= (SELECT max(rowid) FROM requests)-100000"
                )
                db.execute("DELETE FROM usage WHERE day <= ?", (day - self.days,))
        finally:
            db.close()

    async def flush(self, usage):
        if not self.path:
            return
        async with self.lock:
            values = {
                (a, w, k): v
                for a, workers in usage.items()
                for w, row in workers.items()
                for k, v in row.items()
            }
            delta = {
                k: v - self.previous.get(k, 0)
                for k, v in values.items()
                if v != self.previous.get(k, 0)
            }
            for k in delta:
                if k[2] == "peak_worker_vram_bytes":
                    delta[k] = values[k]
            if not self.pending and not delta:
                return
            rows = list(self.pending)
            self.pending.clear()
            try:
                await asyncio.to_thread(self.write, rows, delta)
            except (OSError, sqlite3.Error):
                self.pending.extendleft(reversed(rows))
                logging.exception("Unable to persist operational counters")
            else:
                self.previous = values

    def summary(self, names):
        if not self.path or not self.path.exists():
            return {}
        db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        try:
            data = defaultdict(list)
            for w, a, outcome, ms, q, frames, load in db.execute(
                "SELECT worker,app,outcome,ms,queue,frames,load FROM requests"
            ):
                if w in names:
                    data[w, a].append((outcome, ms, q, frames, load))
            result = {}
            for (w, a), rows in data.items():
                row = result.setdefault(w, {}).setdefault(a, {})
                row["outcomes"] = dict(Counter(r[0] for r in rows))
                for i, field in [(1, "inference_ms"), (2, "queue_ms"), (4, "load_ms")]:
                    times = [
                        r[i]
                        for r in rows
                        if (i != 1 or r[0] == "success") and (i != 4 or r[i])
                    ]
                    if times:
                        row[field] = {
                            "p50": quantile(times, 0.5),
                            "p95": quantile(times, 0.95),
                        }
                good = [r for r in rows if r[0] == "success" and r[3]]
                if good:
                    row["frames_per_second"] = round(
                        1000
                        * sum(r[3] for r in good)
                        / max(1, sum(r[1] for r in good)),
                        2,
                    )
            for (
                w,
                a,
                k,
                v,
            ) in db.execute("""SELECT worker,app,metric,CASE WHEN metric='peak_worker_vram_bytes' THEN max(value)
                      ELSE sum(value) END FROM usage GROUP BY worker,app,metric"""):
                if w in names:
                    result.setdefault(w, {}).setdefault(a, {})[k] = round(v, 6)
            for worker in result.values():
                engine = worker.get("engine", {})
                for key in (
                    "prefill_tps",
                    "decode_tps",
                    "draft_accept",
                    "prefix_hit_rate",
                ):
                    if count := engine.get(key + "_samples"):
                        engine[key] = round(engine.pop(key + "_sum") / count, 2)
            return result
        finally:
            db.close()
