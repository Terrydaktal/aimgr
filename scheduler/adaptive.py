"""Bounded scheduling hints. Hardware admission and invocation checks remain mandatory."""

import time
from collections import defaultdict, deque


def bucket(value, default, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        value = default
    return 1 << (value - 1).bit_length()


def shape(options):
    precision = options.get("precision", "fp32")
    if precision not in ("fp32", "fp16", "bf16", "auto"):
        precision = "fp32"
    return f"{bucket(options.get('size'), 4, 32)}x{bucket(options.get('side'), 2048, 4096)}-{precision}"


class Adaptive:
    def __init__(self):
        self.recent = defaultdict(lambda: deque(maxlen=8))
        self.failures = defaultdict(lambda: deque(maxlen=3))
        self.misses = defaultdict(int)
        self.probe_at = {}
        self.profiles = {}
        self.samples = {}
        self.builds = {}
        self.rgb = set()

    def idle(self, name, base):
        recent = sum(t > time.monotonic() - 300 for t in self.recent[name])
        if recent >= 4:
            return base * 2
        if recent == 1 and name != "whisper":
            return max(1, base // 2)
        return base

    def failed(self, name):
        self.failures[name].append(time.monotonic())

    def cooling(self, name):
        times = self.failures[name]
        return len(times) >= 3 and time.monotonic() - times[0] < 300

    def sample(self, name, value):
        profile = self.profiles.get(name)
        if profile and self.builds.get(name):
            peaks = self.samples.setdefault(name, {})
            if value > peaks.get(profile, 0):
                peaks[profile] = value
                return True
        return False
