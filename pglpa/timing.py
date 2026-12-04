"""One clock for every stage (plan §7: the workstation's), and per-stage timers for the latency budget (§2).

    with timer("stage1"):
        ...
    timer.records -> [{'stage', 't0', 't1', 'dt'}, ...]
"""
from __future__ import annotations

import time
from contextlib import contextmanager

from . import site


def now() -> float:
    """The workstation clock (wall time, s). The Pi stamps camera frames on its own clock: convert them with
    pi_to_ws() (11/29: both on NTP, yet the Pi ran 65-67 ms behind)."""
    return time.time()


PI_SSH = ["-o", "HostKeyAlias=" + site.get("pi_host_alias"), "-o", "ConnectTimeout=5", site.get("pi")]
_pi_offset: float | None = None


def pi_clock_offset(k: int = 40, fast: int = 8) -> tuple[float, float]:
    """Pi minus workstation clock (s) and the round trip (s) it was measured with: k exchanges over ONE ssh
    connection, the median offset of the `fast` quickest (a new ssh per exchange took 0.4-1 s: good to +-0.2 s)."""
    import subprocess
    p = subprocess.Popen(["ssh", *PI_SSH, 'python3 -u -c "import sys,time\nfor l in sys.stdin: '
                          'print(repr(time.time()), flush=True)"'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    ex = []
    try:
        for _ in range(k):
            t0 = time.time()
            p.stdin.write("x\n"); p.stdin.flush()
            tp = float(p.stdout.readline())
            t1 = time.time()
            ex.append((t1 - t0, tp - (t0 + t1) / 2))
            time.sleep(0.02)
    finally:
        p.stdin.close(); p.wait(5)
    ex = sorted(ex[3:])[:fast]                      # the first exchanges pay the interpreter's start
    offs = sorted(o for _, o in ex)
    return offs[len(offs) // 2], ex[-1][0]


def sync_pi() -> float:
    """Measure the Pi's offset now (once per run, at start) and keep it for pi_to_ws(). -> the offset (s)."""
    global _pi_offset
    _pi_offset = pi_clock_offset()[0]
    return _pi_offset


def pi_to_ws(t_pi: float) -> float:
    """A Pi time stamp on the workstation clock (sync_pi() first)."""
    if _pi_offset is None:
        raise RuntimeError("timing.sync_pi() first: the Pi's clock is not the workstation's")
    return t_pi - _pi_offset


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
