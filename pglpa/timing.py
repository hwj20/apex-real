"""One clock for every stage (plan §7: the workstation's), and per-stage timers for the latency budget (§2).

    with timer("stage1"):
        ...
    timer.records -> [{'stage', 't0', 't1', 'dt'}, ...]
"""
from __future__ import annotations

import time
from contextlib import contextmanager


def now() -> float:
    """The workstation clock (wall time, s). The Pi stamps camera frames on its own clock; client.rgbdt() returns
    that stamp, and hw.Robot keeps both on NTP time (checked by latency.py's clock-offset measurement)."""
    return time.time()


class StageTimer:
    def __init__(self):
        self.records: list[dict] = []

    @contextmanager
    def __call__(self, stage: str, **extra):
        t0 = now()
        try:
            yield
        finally:
            t1 = now()
            self.records.append({"stage": stage, "t0": t0, "t1": t1, "dt": t1 - t0, **extra})

    def total(self, stage: str) -> float:
        return sum(r["dt"] for r in self.records if r["stage"] == stage)

    def summary(self) -> dict:
        out: dict[str, list] = {}
        for r in self.records:
            out.setdefault(r["stage"], []).append(r["dt"])
        return {k: {"n": len(v), "median": sorted(v)[len(v) // 2], "max": max(v)} for k, v in out.items()}
