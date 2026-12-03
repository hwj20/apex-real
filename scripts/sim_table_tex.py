"""The paper's Table I from sim_run.py results (launches that carry their own truth).

    python scripts/sim_table_tex.py ~/pglpa_trials/simQ_gaussian ~/pglpa_trials/simQ_state

Per method and scenario: prevented / harmful launches, undisturbed / the others. Prints LaTeX rows, one block per run.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

SCEN = ("S1L", "S2L", "S4", "S2X", "S3")
ROWS = (("pglpa", r"\name{}"), ("llm_state", "LLM on state (no rollouts)"), ("vlm_direct2", "VLM on images (two frames)"),
        ("reactive_ttc", "Reactive-TTC rule"), ("none", "Never act"),
        ("pglpa_nodesc", r"\name{}, no outcome numbers in prompt"), ("pglpa_notrigger", r"\name{}, no graph trigger"))
for d in sys.argv[1:]:
    R = [json.loads(l) for l in open(Path(d).expanduser() / "trials.jsonl")]
    C = defaultdict(list)
    for r in R:
        C[(r["method"], r["scenario"])].append(r)
    per = R[0].get("perception")
    print(f"% {d}: {len(R)} trials, {per}")
    first = True
    for m, name in ROWS:
        if not any((m, s) in C for s in SCEN):
            continue
        cells, H, B = [], [0, 0], [0, 0]
        for s in SCEN:
            rs = C.get((m, s), [])
            h = [r for r in rs if r["launch"]["harmful"]]
            b = [r for r in rs if not r["launch"]["harmful"]]
            H[0] += sum(r["success"] for r in h); H[1] += len(h)
            B[0] += sum(r["success"] for r in b); B[1] += len(b)
            if s != "S3":
                cells.append(f"{sum(r['success'] for r in h)}/{len(h)}")
            cells.append(f"{sum(r['success'] for r in b)}/{len(b)}")
        bold = (lambda x: r"\textbf{" + x + "}") if m == "pglpa" else (lambda x: x)
        lead = {"gaussian": "Gaussian", "state": "Noisy state"}.get(per, per) if first else ""
        print(f"{lead} & {name} & " + " & ".join(cells) + f" & {bold(f'{H[0]}/{H[1]}')} & {bold(f'{B[0]}/{B[1]}')}\\\\")
        first = False
