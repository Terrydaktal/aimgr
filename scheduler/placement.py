"""Learn cold load and per-item serving costs, scoped to each worker revision."""

import time
from collections import defaultdict, deque, Counter
from statistics import median


class Placement:
    def __init__(self):
        self.samples = defaultdict(lambda: deque(maxlen=40))
        self.caps = {}
        self.sequences = defaultdict(Counter)
        self.previous = {}
        self.decisions = {}
        self.ooms = Counter()
        self.chat_restore = defaultdict(lambda: deque(maxlen=12))

    def observe(self, name, device, count, elapsed, load=0):
        if elapsed > 0:
            self.samples[name, device, "unit"].append(elapsed / max(1, count))
        if load > 0:
            self.samples[name, device, "load"].append(load)

    def estimate(self, name, device, count, warm=False):
        unit = self.samples.get((name, device, "unit"), ())
        load = self.samples.get((name, device, "load"), ())
        if len(unit) < 3 or not (warm or load):
            return None
        return round(median(unit) * count + (0 if warm else median(load)), 1)

    def choose(self, name, count, small, bulk):
        cpu, gpu = (self.estimate(name, d, count) for d in ("cpu", "gpu"))
        cpu_first = small or (
            not bulk and cpu is not None and gpu is not None and cpu < gpu * 0.85
        )
        self.decisions[name] = dict(
            cpu_ms=cpu,
            gpu_ms=gpu,
            items=count,
            reason="small query"
            if small
            else "estimated CPU advantage"
            if cpu_first
            else "GPU subject to admission",
        )
        return cpu_first

    def learn_next(self, client, name):
        now = time.monotonic()
        prev, stamp = self.previous.get(client, (None, 0))
        if prev and now - stamp < 10 and prev != name:
            self.sequences[prev][name] += 1
        self.previous[client] = (name, now)
        choices = self.sequences[name]
        if choices.total() >= 5:
            target, count = choices.most_common(1)[0]
            if count / choices.total() >= 0.8:
                return target

    def safe_width(self, key, width, oom=False, actual=None):
        if oom:
            self.ooms[key[0]] += 1
            self.caps[key] = min(
                self.caps.get(key, 32), max(1, min(actual or width, width // 2))
            )
        return min(width, self.caps.get(key, width))

    def idle(self, name, base, recent):
        loads = [
            ms for d in ("cpu", "gpu") for ms in self.samples.get((name, d, "load"), ())
        ]
        if recent >= 2 and loads:
            return min(max(base, round(median(loads) / 1000 * 20)), max(base, 300))
        return base

    def borrow_after(self, owner, base, bulk):
        # Never displace an active chat. Short background work can wait
        # longer if recent restores were expensive. The delay is bounded.
        costs = self.chat_restore.get(owner)
        return base + (min(base, median(costs) / 1000) if bulk and costs else 0)
