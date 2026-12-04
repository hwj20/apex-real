"""The paper's simulation numbers from the trial logs (12/1): one place that reads sim_trials' JSON lines and prints
every count, split and timing the text quotes, so the paper is filled from this output and not by hand.

    $PY scripts/sim_tables.py dir [dir ...]        (later dirs override earlier ones per scenario x method)
"""
from __future__ import annotations

import collections
import json
import statistics as st
import sys
from math import comb
from pathlib import Path

SCEN = ("S1", "S1L", "S2", "S2L", "S4", "S2X", "S3", "S5H", "S5B")


def fisher(a, b, c, d):                      # two-sided exact test on [[a, b], [c, d]]
    n = a + b + c + d
    pr = lambda x: comb(a + b, x) * comb(c + d, a + c - x) / comb(n, a + c)      # noqa: E731
    p0 = pr(a)
    return sum(pr(x) for x in range(max(0, a + c - (c + d)), min(a + b, a + c) + 1) if pr(x) <= p0 * (1 + 1e-9))


def load(dirs):
    cells = {}
    for d in dirs:
        seen = collections.defaultdict(list)
        for line in open(Path(d) / "trials.jsonl"):
            r = json.loads(line)
            seen[(r["scenario"], r["method"])].append(r)
        cells.update(seen)                     # a later directory replaces the whole cell
    return cells


def main():
    C = load(sys.argv[1:])
    methods = sorted({m for _, m in C})
    print("method".ljust(14) + "".join(s.rjust(10) for s in SCEN) + "   hazards   all")
    for m in methods:
        row, hz, al = "", [0, 0], [0, 0]
        for s in SCEN:
            R = C.get((s, m))
            if not R:
                row += "-".rjust(10); continue
            k = sum(r["success"] for r in R)
            row += f"{k}/{len(R)}".rjust(10)
            al[0] += k; al[1] += len(R)
            if s not in ("S3", "S5B", "S2X"):
                hz[0] += k; hz[1] += len(R)
        print(m.ljust(14) + row + f"   {hz[0]}/{hz[1]}   {al[0]}/{al[1]}")
    print("\nper method x scenario: acted, paths, no-action failures, sim/llm calls per trial, command time, Stage I time")
    for m in methods:
        for s in SCEN:
            R = C.get((s, m))
            if not R:
                continue
            A = [r for r in R if r["acted"]]
            comp = [d["compute"] for r in R for d in r["decisions"] if d.get("n_cand")]
            calls = [r["calls"] for r in R if r.get("calls")]
            print(f"  {m:13s} {s:4s} acted {len(A):3d}/{len(R)}  {dict(collections.Counter(r['acted']['path'] for r in A))}"
                  f"  fail-no-act {sum(1 for r in R if not r['acted'] and not r['success'])}"
                  + (f"  sim {st.mean(c['sim'] for c in calls):.1f} llm {st.mean(c['llm'] for c in calls):.2f}" if calls else "")
                  + (f"  cmd {st.median(r['acted']['t'] for r in A):.2f} s" if A else "")
                  + (f"  stage1 med {st.median(comp):.2f} p90 {sorted(comp)[int(.9 * len(comp))]:.2f} s" if comp else ""))
    ref = "pglpa" if "pglpa" in methods else "pglpa_full"
    print(f"\nFisher exact, {ref} vs each (two-sided p)")
    haz = [s for s in SCEN if s not in ("S3", "S5B", "S2X")]
    for other in methods:
        if other == ref:
            continue
        out = []
        for name, group in [(s, (s,)) for s in SCEN] + [("hazards", haz)]:
            A = [r for s in group for r in C.get((s, ref), [])]
            B = [r for s in group for r in C.get((s, other), [])]
            if A and B:
                a, b = sum(r["success"] for r in A), sum(r["success"] for r in B)
                out.append(f"{name} {a}/{len(A)} vs {b}/{len(B)} p={fisher(a, len(A) - a, b, len(B) - b):.3g}")
        print(" ", other.ljust(15), "; ".join(out))
    print("\nS2X: launches that would knock the bottle, prevented | launches that pass it, left alone")
    for m in methods:
        R = C.get(("S2X", m))
        if R:
            H = [r for r in R if r["launch"]["harmful"]]
            B = [r for r in R if not r["launch"]["harmful"]]
            print(" ", m.ljust(15), f"{sum(r['success'] for r in H)}/{len(H)} | {sum(r['success'] for r in B)}/{len(B)}")
    print("\nS1 + S1L by nominal time to the edge")
    for m in methods:
        R = (C.get(("S1", m)) or []) + (C.get(("S1L", m)) or [])
        if R:
            parts = []
            for lo, hi in ((1.5, 2.5), (2.5, 3.5), (4.0, 5.0), (5.0, 6.0)):
                q = [r["success"] for r in R if lo <= r["launch"]["tau_nom"] < hi]
                parts.append(f"{lo:g}-{hi:g}: {sum(q)}/{len(q)}")
            print(" ", m.ljust(13), "  ".join(parts))
    print("\nS3 by kind (correct inaction)")
    for m in methods:
        R = C.get(("S3", m))
        if R:
            k = collections.Counter((r["launch"].get("kind"), r["success"]) for r in R)
            print(" ", m.ljust(13), {f"{kind}": f"{k[(kind, True)]}/{k[(kind, True)] + k[(kind, False)]}"
                                     for kind in ("passes by", "harmless thing falls")})
    print("\nqueries per trial and seconds per query (VLM)")
    for m in methods:
        if m.startswith("vlm"):
            R = [r for s in SCEN for r in (C.get((s, m)) or [])]
            c = [d["compute"] for r in R for d in r["decisions"]]
            bad = sum("unreadable" in d["reason"] for r in R for d in r["decisions"])
            print(f"  {m}: {len(R)} trials, {len(c) / len(R):.1f} queries/trial, median {st.median(c):.2f} s, "
                  f"acted in {sum(1 for r in R if r['acted'])}, unreadable replies {bad}/{len(c)}")


if __name__ == "__main__":
    main()
