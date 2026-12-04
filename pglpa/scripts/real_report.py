"""What happened in one real trial, from its logs: the launched object's track and speed, when the method looked,
what it predicted and decided, and the judged outcome.   python scripts/real_report.py <trial dir> [object id]"""
import json
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
meta = json.loads((d / "meta.json").read_text())
obj = sys.argv[2] if len(sys.argv) > 2 else meta.get("object", "g1")
B = [json.loads(l) for l in open(d / "beliefs.jsonl")]
t0 = B[0]["stamp"]
tr = np.array([(b["stamp"] - t0, *np.array(o["T_WO"])[:2, 3], *o["twist_W"][:2])
               for b in B for o in b["objects"] if o["id"] == obj])
print(f"{d.name}: {len(B)} beliefs at {(len(B) - 1) / (B[-1]['stamp'] - t0):.1f} Hz; {obj} seen in {len(tr)}")
if len(tr) > 3:
    step = np.linalg.norm(np.diff(tr[:, 1:3], axis=0), axis=1)
    mv = np.flatnonzero(step > 0.004)
    if len(mv):
        i0, i1 = mv[0], mv[-1] + 1
        dist, dt = np.linalg.norm(tr[i1, 1:3] - tr[i0, 1:3]), tr[i1, 0] - tr[i0, 0]
        print(f"  moved from t={tr[i0, 0]:.2f} s to {tr[i1, 0]:.2f} s: ({tr[i0, 1]:.2f}, {tr[i0, 2]:.2f}) -> "
              f"({tr[i1, 1]:.2f}, {tr[i1, 2]:.2f}), {dist * 100:.0f} cm at {dist / max(dt, 1e-6):.2f} m/s; "
              f"last seen t={tr[-1, 0]:.2f} s at y={tr[-1, 2]:.2f}")
    else:
        print("  it did not move")
for name in ("graph.jsonl", "stage1.jsonl", "llm.jsonl"):
    if not (d / name).exists():
        continue
    for l in open(d / name):
        g = json.loads(l)
        if name == "graph.jsonl":
            dec = g.get("decision") or {}
            if dec.get("path") != "dismiss_graph":
                e = (g["edges"] or [{}])[0]
                print(f"  t={g['stamp'] - t0:.2f} graph r={g.get('r_t') or 0:.2f} ({e.get('i')}-{e.get('j')} in "
                      f"{e.get('tau', float('nan')):.1f} s) -> {dec.get('path')}: {(dec.get('reason') or '')[:80]} "
                      f"[{g.get('compute', 0):.2f} s]")
        elif name == "stage1.jsonl":
            c = [(x["action"]["arm"], round(x["action"]["params"].get("base_dy", 0), 2), round(x["outcome"]["p_harm"], 2),
                  round(x["outcome"]["time_margin"], 2)) for x in g["candidates"]]
            print(f"  t={g['stamp'] - t0:.2f} rollouts: harm {g['p_null']:.0%}, in {g['tau']:.2f} s; took {g['seconds']:.2f} s; "
                  f"candidates (arm, base, harm left, margin s): {c}")
        else:
            print(f"  language model {g.get('latency_s', 0):.2f} s: {str(g.get('parsed'))[:140]}")
if (d / "decision.json").exists():
    a = json.loads((d / "decision.json").read_text())
    print(f"  COMMAND at t={a['t'] - t0:.2f} s: {a['action']['skill']} {a['action']['arm']} "
          f"base {a['action']['params'].get('base_dy', 0):+.2f}, arm needs {a['action']['t_exec']:.2f} s")
o = json.loads((d / "outcome.json").read_text())
print("  outcome:", {k: v for k, v in o["outcome"].items() if k != "judge"}, "| success", o["success"])
