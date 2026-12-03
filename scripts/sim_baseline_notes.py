"""What the baselines did in a sim_run.py result: for the harmful launches of each method, how often it said
'intervene' at all, how often a named action could be carried out, when, and what then happened.

    python scripts/sim_baseline_notes.py ~/pglpa_trials/simQ_gaussian [--methods llm_state,vlm_direct2,reactive_ttc]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--methods", default="llm_state,vlm_direct2,reactive_ttc,pglpa")
a = ap.parse_args()
R = [json.loads(l) for l in open(a.run.expanduser() / "trials.jsonl")]
for m in a.methods.split(","):
    H = [r for r in R if r["method"] == m and r["launch"]["harmful"]]
    B = [r for r in R if r["method"] == m and not r["launch"]["harmful"]]
    if not H:
        continue
    said = [r for r in H if any(d["path"] in ("full", "reflex") for d in r["decisions"])]
    acted = [r for r in H if r["acted"]]
    first_yes = [next(d["t"] for d in r["decisions"] if d["path"] in ("full", "reflex")) for r in said]
    t_act = [r["acted"]["t"] for r in acted]
    late = [r for r in acted if r["acted"]["t"] + r["acted"]["t_exec"] > r["launch"]["t_end"]]
    won = [r for r in acted if r["success"]]
    print(f"{m}: {len(H)} harmful launches; said 'intervene' at least once in {len(said)}"
          + (f" (first a median {np.median(first_yes):.1f} s after the launch began)" if said else "")
          + f"; an action that could be carried out in {len(acted)}"
          + (f" (commanded a median {np.median(t_act):.1f} s in; the harm, left alone, came a median "
             f"{np.median([r['launch']['t_end'] for r in acted]):.1f} s in)" if acted else "")
          + f"; of those, the hand could not be in place before the harm in {len(late)}; prevented {len(won)}")
    print(f"    by scenario (said / acted / prevented / harmful): " + "  ".join(
        f"{s} {sum(r['scenario'] == s for r in said)}/{sum(r['scenario'] == s for r in acted)}/"
        f"{sum(r['scenario'] == s for r in won)}/{sum(r['scenario'] == s for r in H)}"
        for s in ("S1L", "S2L", "S4", "S2X")))
    out = [r for r in B if r["acted"]]
    print(f"    {len(B)} harmless launches: set out in {len(out)}, called back in "
          f"{sum(r.get('called_back') is not None for r in out)}, touched the object in "
          f"{sum(bool(r['outcome'].get('robot_touched')) for r in B)}, caused harm in {sum(bool(r['outcome']['harm']) for r in B)}")
