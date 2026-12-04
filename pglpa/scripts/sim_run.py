"""Closed-loop trials in simulation through the one trial loop the robot uses (api.run_trial) (12/2).

    MUJOCO_GL=egl PYTHONPATH=. $PY scripts/sim_run.py --scenarios S1L,S2L --methods pglpa,llm_state [--n 30] [--seed 1]
        [--out ~/pglpa_trials/simG_x]
-> one JSON line per trial in <out>/trials.jsonl (read by scripts/sim_tables.py) and a table per scenario x method.
Seed 0 is the development set of launches, seed 1 the held-out one.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "xlr"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import api, llm, methods, scenarios, scene_config                    # noqa: E402
from pglpa.sim import rollout                                             # noqa: E402
from pglpa.backends.sim import SimBackend, load_robot                      # noqa: E402
from pglpa.perception.gaussian import SceneModel                           # noqa: E402
from pglpa.types import SupportSurface                                     # noqa: E402


T_TRIAL = 15.0     # s: a trial is no longer than this (the truth of a launch is still its 30 s left alone)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--scenarios", default="S1L,S2")
    ap.add_argument("--methods", default="pglpa,llm_state")
    ap.add_argument("--model", type=Path, default=Path.home() / "pglpa_trials" / "scene_model_1201")
    ap.add_argument("--robot", type=Path, default=Path.home() / "pglpa_trials" / "robot_pose_1202.json")
    ap.add_argument("--out", type=Path, default=Path.home() / "pglpa_trials" / "simG")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perception", choices=("state", "gaussian"), default="state",
                    help="state: noisy object positions; gaussian: rendered RGB-D through the robot's own perception")
    a = ap.parse_args()
    model = SceneModel.load(a.model)
    support = SupportSurface("table", np.asarray(scene_config.TABLE.support_W, float), 0.0)
    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / "trials.jsonl", "a")
    table = {}
    for scen in a.scenarios.split(","):
        Ls = scenarios.launches(scen, a.n, a.seed, model, support)
        robot, cam = load_robot(a.robot, scenarios.ROBOT_FWD.get(scen, 0.0), pan=scenarios.HEAD_PAN.get(scen, 0.0))
        for L in Ls:                               # what each launch does by itself, run out to the end: its truth
            w = SimBackend(L, model, robot, cam, support, np.random.default_rng(0)).world
            L["t_end"] = min(w.run_out(), T_TRIAL)
            out = w.outcome()
            L["harmful"] = bool(out["harm"])
        for name in a.methods.split(","):
            m = methods.make(name)
            if name != "none" and not name.startswith("reactive_ttc") and not name.startswith("vla"):
                llm.warm()                         # a process's first request is slow (the robot does the same)
            for i, L in enumerate(Ls):             # every method meets the same launches
                be = SimBackend(L, model, robot, cam, support, np.random.default_rng(1000 + i + 7919 * a.seed),
                                images="robot" if m.streaming else m.needs_images, perception=a.perception)
                r = api.run_trial(be, m.begin(robot), scen, be.seconds)
                r["launch"], r["perception"] = L, a.perception
                log.write(json.dumps(r) + "\n"); log.flush()
                table.setdefault((scen, name), []).append(r["success"])
                print(scen, name, i, "acted" if r["acted"] else "-", (r["acted"] or {}).get("path", ""),
                      r["outcome"], "OK" if r["success"] else "FAIL", f"[unstable rollouts so far: {rollout.UNSTABLE}]",
                      flush=True)
    print("\n| scenario | method | success |")
    for (s, m), v in table.items():
        print(f"| {s} | {m} | {sum(v)}/{len(v)} |")


if __name__ == "__main__":
    main()
