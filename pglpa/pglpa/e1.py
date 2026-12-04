"""E1, prediction accuracy (plan §6, H1, Table III): the do-nothing rollout from perceived state, against what
the ground-truth camera saw.

One trial = one launch, robot still. replay(): a perception backend runs over the trial's raw recording frame by
frame (the same data for every backend); at 0.3, 0.6 and 1.0 s after the launched object enters (first seen on the
table), the belief of that moment is rolled out N times -> a prediction: does an event happen to the object (it
falls off / touches another object), when, where. evaluate(): predictions against outcome.json -> the table's
numbers: occurrence accuracy, |dtau| (s), event position error (cm), calibration of p (Brier, reliability bins).

Clocks: frames carry the Pi's exposure times; meta.json's clock_offset (Pi minus workstation, measured at record
time) puts them on the workstation clock that outcome.json uses (plan §7).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .sim import rollout
from .types import SceneBelief, to_jsonable

HORIZONS = (0.3, 0.6, 1.0)        # s after entry
N = 32
SIM_HORIZON = 6.0


def predict(belief: SceneBelief, obj: str, n: int = N, horizon: float = SIM_HORIZON, seed: int = 0) -> dict:
    """The first event of body obj in each of n rollouts (every tracked object dynamic) -> p_event, kind shares,
    tau (median and 10-90 %, s after the belief's stamp) and the mean event position of the commonest kind."""
    R = rollout.run(belief, [o.id for o in belief.objects], n=n, horizon=horizon, seed=seed)
    firsts = []
    for ev in R.events:
        mine = [e for e in ev if e.a == obj or e.b == obj]
        firsts.append(min(mine, key=lambda e: e.t) if mine else None)
    hit = [e for e in firsts if e is not None]
    kinds = [_kind(e, obj) for e in hit]
    out = {"stamp": belief.stamp, "n": n, "p_event": len(hit) / n,
           "kinds": {k: kinds.count(k) / n for k in sorted(set(kinds))}}
    if hit:
        top = max(set(kinds), key=kinds.count)
        ts = np.array([e.t for e in hit])
        P = np.array([e.pos for e, k in zip(hit, kinds) if k == top])
        out.update(kind=top, tau=float(np.median(ts)), tau_10=float(np.quantile(ts, 0.1)),
                   tau_90=float(np.quantile(ts, 0.9)), pos=P.mean(0)[:2].tolist())
    return out


def _kind(e, obj) -> str:
    if e.kind == "fall":
        return "fall"
    other = e.b if e.a == obj else e.a
    return f"contact:{other}"


def entry_index(beliefs: list[SceneBelief], obj: str) -> int | None:
    """The first frame where obj is seen inside the table polygon (it has arrived from the ramp)."""
    for k, b in enumerate(beliefs):
        o = next((o for o in b.objects if o.id == obj), None)
        if o is not None and b.supports and b.supports[0].contains(o.p[None, :2])[0]:
            return k
    return None


def launched(beliefs: list[SceneBelief]) -> str | None:
    first, last = {}, {}
    for b in beliefs:
        for o in b.objects:
            first.setdefault(o.id, o.p); last[o.id] = o.p
    moved = {k: float(np.linalg.norm(last[k][:2] - first[k][:2])) for k in first}
    return max(moved, key=moved.get) if moved else None


def replay(rec, perception, obj: str | None, log=None, n: int = N) -> dict:
    """rec: d415.Recording; perception: a backend (update(frame) -> SceneBelief); obj: the launched body's id.
    log(belief) is called per frame (beliefs.jsonl). -> {'entry_t', 'predictions': [{after, ...predict()}],
    'frames', 'seen'}."""
    beliefs = []
    for f in rec.frames(with_depth=getattr(perception, "needs_depth", False)):
        b = perception.update(f)
        beliefs.append(b)
        if log is not None:
            log(b)
    if obj is None:                         # a backend without labels: the launched object is the one that moved most
        obj = launched(beliefs)
    k0 = entry_index(beliefs, obj) if obj else None
    out = {"obj": obj, "frames": len(beliefs), "seen": sum(any(o.id == obj for o in b.objects) for b in beliefs),
           "entry_t": None, "predictions": []}
    if k0 is None:
        return out
    t0 = beliefs[k0].stamp
    out["entry_t"] = t0
    stamps = np.array([b.stamp for b in beliefs])
    for h in HORIZONS:
        k = int(np.searchsorted(stamps, t0 + h, side="right")) - 1
        b = beliefs[k]
        if not any(o.id == obj for o in b.objects):
            out["predictions"].append({"after": h, "lost": True, "stamp": b.stamp})
            continue
        out["predictions"].append({"after": h, "obs_s": b.stamp - t0, **predict(b, obj, n)})
    return out


# ---------------------------------------------------------------- metrics
def evaluate(trials: list[Path], backend: str) -> dict:
    """Per horizon over the trials with both a replay_<backend>/predictions.json and an outcome.json."""
    rows = {h: [] for h in HORIZONS}
    for d in trials:
        pf, of = d / f"replay_{backend}" / "predictions.json", d / "outcome.json"
        if not (pf.exists() and of.exists()):
            continue
        pr, gt = json.loads(pf.read_text()), json.loads(of.read_text())
        off = json.loads((d / "meta.json").read_text()).get("clock_offset", 0.0)
        happened = gt["event"] != "none"
        for p in pr["predictions"]:
            r = {"trial": d.name, "happened": happened, "lost": p.get("lost", False)}
            if not r["lost"]:
                r["p"] = p["p_event"]
                if happened and "tau" in p:
                    r["dtau"] = abs((p["stamp"] - off + p["tau"]) - gt["t"])
                    r["dpos_cm"] = 100 * float(np.linalg.norm(np.subtract(p["pos"], gt["pos"][:2])))
                    r["kind_ok"] = p["kind"] == gt["event"] or (p["kind"].startswith("contact") and
                                                                gt["event"].startswith("contact"))
            rows[p["after"]].append(r)
    table = {}
    for h, rs in rows.items():
        ok = [r for r in rs if not r["lost"]]
        if not rs:
            continue
        p = np.array([r["p"] for r in ok]); y = np.array([r["happened"] for r in ok], float)
        dt = [r["dtau"] for r in ok if "dtau" in r]
        dp = [r["dpos_cm"] for r in ok if "dpos_cm" in r]
        bins = np.linspace(0, 1, 6)
        rel = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
            if m.any():
                rel.append({"bin": [float(lo), float(hi)], "n": int(m.sum()), "p_mean": float(p[m].mean()),
                            "freq": float(y[m].mean())})
        table[h] = {"trials": len(rs), "lost": len(rs) - len(ok),
                    "accuracy": float(((p >= 0.5) == (y > 0.5)).mean()) if len(ok) else None,
                    "brier": float(((p - y) ** 2).mean()) if len(ok) else None,
                    "dtau_median_s": float(np.median(dt)) if dt else None, "dtau_mean_s": float(np.mean(dt)) if dt else None,
                    "dpos_median_cm": float(np.median(dp)) if dp else None, "reliability": rel, "rows": rs}
    return table


def latex_row(backend: str, table: dict, h: float = 1.0) -> str:
    """One Table III row: backend & accuracy & |dtau| & position error & Brier (at h s after entry)."""
    t = table.get(h)
    if not t:
        return f"{backend} & -- & -- & -- & -- \\\\"
    f = lambda v, s: "--" if v is None else s.format(v)      # noqa: E731
    return (f"{backend} & {f(t['accuracy'] and 100 * t['accuracy'], '{:.0f}\\%')} & {f(t['dtau_median_s'], '{:.2f}')} & "
            f"{f(t['dpos_median_cm'], '{:.1f}')} & {f(t['brier'], '{:.3f}')} \\\\")


def save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), indent=1))
