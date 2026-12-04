"""Methods deciding on recorded trials through the one trial loop (api.run_trial) (12/2). Nothing moves.

    PYTHONPATH=. $PY scripts/replay_run.py [--methods pglpa,llm_state] [--scenario S1] trial_dir ...
-> one JSON line per (trial, method) in ~/pglpa_trials/replay_trials.jsonl and a line each on the terminal.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "xlr"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import api, methods                                       # noqa: E402
from pglpa.backends.replay import ReplayBackend                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="pglpa,llm_state")
    ap.add_argument("--scenario", default="S1")
    ap.add_argument("--model", type=Path, default=Path.home() / "pglpa_trials" / "scene_model_1201")
    ap.add_argument("--out", type=Path, default=Path.home() / "pglpa_trials" / "replay_trials.jsonl")
    ap.add_argument("trials", nargs="+", type=Path)
    a = ap.parse_args()
    for d in a.trials:
        for name in a.methods.split(","):
            be = ReplayBackend(d, a.model)
            r = api.run_trial(be, methods.make(name).begin(be.robot), a.scenario, be.until)
            r["trial"] = str(d)
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
            act = r["acted"]
            print(d.name, name, f"frames {r['outcome']['frames']}", f"recorded: {r['outcome']['recorded']}",
                  f"ACT {act['skill']} {act['arm']} at {r['outcome']['acted_at_s']:.2f} s ({act['path']})" if act
                  else "no action", "|", (r["decisions"][-1]["reason"][:90] if r["decisions"] else ""), flush=True)


if __name__ == "__main__":
    main()
