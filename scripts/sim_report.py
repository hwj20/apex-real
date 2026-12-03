"""Results of sim_run.py where every launch carries its own truth ('harmful': what happens if nobody acts).

    python scripts/sim_report.py <run dir> [<run dir> ...]

Per method and scenario: of the launches that would come to harm, harm prevented; of those that would not, left
undisturbed (no harm, and the robot's hand did not touch the object) - with how often the robot set out at all and
how often it called its hand back.
"""
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path


def fisher(a, b, c, d):
    n, r1, c1 = a + b + c + d, a + b, a + c
    p = lambda x: comb(r1, x) * comb(n - r1, c1 - x) / comb(n, c1)   # noqa: E731
    p0 = p(a)
    return sum(p(x) for x in range(max(0, c1 - (n - r1)), min(r1, c1) + 1) if p(x) <= p0 * (1 + 1e-9))


for d in sys.argv[1:]:
    R = [json.loads(l) for l in open(Path(d).expanduser() / "trials.jsonl")]
    C = defaultdict(list)
    for r in R:
        C[(r["method"], r["scenario"])].append(r)
    methods = sorted({m for m, _ in C})
    scens = [s for s in ("S1L", "S2L", "S4", "S2X", "S3") if any((m, s) in C for m in methods)]
    print(f"== {d}: {len(R)} trials ({R[0].get('perception')})")
    print("harm prevented / launches that would harm   |   left undisturbed / launches that would not"
          "   [set out on those, called back]")
    tot = {}
    for m in methods:
        cells, H, B = [], [0, 0], [0, 0]
        for s in scens:
            rs = C.get((m, s), [])
            h = [r for r in rs if r["launch"]["harmful"]]
            b = [r for r in rs if not r["launch"]["harmful"]]
            H[0] += sum(r["success"] for r in h); H[1] += len(h)
            B[0] += sum(r["success"] for r in b); B[1] += len(b)
            out = sum(r["acted"] is not None for r in b)
            back = sum(r.get("called_back") is not None for r in b)
            cells.append(f"{s} {sum(r['success'] for r in h)}/{len(h)} | {sum(r['success'] for r in b)}/{len(b)} [{out},{back}]")
        tot[m] = (H, B)
        print(f"  {m:16s} " + "   ".join(cells) + f"   ALL {H[0]}/{H[1]} | {B[0]}/{B[1]}")
    ref = "pglpa" if "pglpa" in tot else methods[0]
    for m in methods:
        if m != ref:
            (a, n), (b, k) = tot[ref][0], tot[m][0]
            (a2, n2), (b2, k2) = tot[ref][1], tot[m][1]
            print(f"  {ref} vs {m}: harm prevented p={fisher(a, n - a, b, k - b):.2g}; left undisturbed p={fisher(a2, n2 - a2, b2, k2 - b2):.2g}")
    bad = [(r["method"], r["scenario"]) for r in R if r["outcome"].get("unstable")]
    print(f"  trials in which the simulated world's physics blew up: {len(bad)}" + (f" {bad}" if bad else ""))
    for m in methods:
        t = [r["acted"]["t"] for (mm, s), rs in C.items() if mm == m for r in rs if r["acted"]]
        if t:
            t.sort(); print(f"  {m}: command a median {t[len(t)//2]:.2f} s after the launch began ({len(t)} commands)")
