"""Content-free operational history. The gateway never waits on SQLite per request."""

import asyncio
import logging
import math
import secrets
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
        self.recent = defaultdict(lambda: deque(maxlen=50))
        self.pending = deque(maxlen=4096)
        self.path = None
        self.previous = {}
        self.lock = asyncio.Lock()

    def record(
        self, name, app, outcome, elapsed=0, queue=0, frames=0, load=0, prepare=0
    ):
        self.pending.append(
            (
                int(time.time()),
                name,
                app,
                outcome,
                elapsed,
                queue,
                frames,
                load,
                prepare,
            )
        )
        if outcome == "success":
            self.recent[name].append(elapsed)

    @contextmanager
    def track(self, name, label):
        app = label if label in ("pi", "iris", "tgbackman", "diarise") else "other"
        key = secrets.token_hex(8)
        start = time.monotonic()
        job = self.jobs[key] = dict(
            id=key, worker=name, application=app, start=start, phase="queued"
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
                max(
                    0,
                    round(1000 * (ready - job["start"]))
                    - job.get("load", 0)
                    - job.get("prepare", 0),
                ),
                job.get("frames", 0),
                job.get("load", 0),
                job.get("prepare", 0),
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
                    request_id=job.get("request_id"),
                    worker=worker,
                    application=job["application"],
                    phase=job["phase"],
                    priority=job.get("priority", "user"),
                    position=job.get("position"),
                    reason=job.get("reason"),
                    device=job.get("device"),
                    items=job.get("items"),
                    cancellable=bool(
                        job.get("task")
                        and "ready" not in job
                        and not job.get("committed")
                    ),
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
                # A companion table leaves the original 8-column writer usable on rollback.
                db.execute(
                    "CREATE TABLE IF NOT EXISTS phases (request_id INTEGER PRIMARY KEY, prepare INTEGER)"
                )
                for row in rows:
                    cursor = db.execute(
                        "INSERT INTO requests VALUES (?,?,?,?,?,?,?,?)", row[:8]
                    )
                    db.execute(
                        "INSERT OR REPLACE INTO phases VALUES(?,?)",
                        (cursor.lastrowid, row[8]),
                    )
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
                db.execute(
                    "DELETE FROM phases WHERE request_id < (SELECT min(rowid) FROM requests)"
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
            modern = db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='phases'"
            ).fetchone()
            for w, a, outcome, ms, q, frames, load, prep in db.execute(
                "SELECT worker,app,outcome,ms,queue,frames,load,"
                + (
                    "prepare FROM requests LEFT JOIN phases ON requests.rowid=phases.request_id"
                    if modern
                    else "NULL FROM requests"
                )
            ):
                if w in names:
                    data[w, a].append(
                        (
                            outcome,
                            ms,
                            q if prep is not None else max(0, q - load),
                            frames,
                            load,
                            prep,
                        )
                    )
            result = {}
            for (w, a), rows in data.items():
                row = result.setdefault(w, {}).setdefault(a, {})
                row["outcomes"] = dict(Counter(r[0] for r in rows))
                for i, field in [
                    (1, "inference_ms"),
                    (2, "queue_ms"),
                    (4, "load_ms"),
                    (5, "preparation_ms"),
                ]:
                    times = [
                        r[i]
                        for r in rows
                        if r[i] is not None
                        and (i != 1 or r[0] == "success")
                        and (i != 4 or r[i])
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
                        # Zero-valued deltas are omitted by flush. All-miss or
                        # zero-acceptance samples can have a count but no sum.
                        engine[key] = round(engine.pop(key + "_sum", 0) / count, 2)
            return result
        finally:
            db.close()
