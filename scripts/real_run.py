"""One live trial on the robot through the same trial loop the simulation uses (api.run_trial) (12/2).

    PYTHONPATH=. $PY scripts/real_run.py --scenario S2L --method pglpa --object g1 --rep 1 [--seconds 12] [--arm]

Without --arm (the default) nothing moves: the decision and the action are logged and printed (a dry run). --arm
only with someone watching. The ground-truth webcam labels the outcome.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "xlr"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import api, methods                                       # noqa: E402
from pglpa.backends.real import RealBackend                          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--method", default="pglpa", choices=methods.NAMES)
    ap.add_argument("--object", default="g1", help="the scene model's id or name of the launched object")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--arm", action="store_true", help="move the arm (only with someone watching)")
    ap.add_argument("--perception", choices=("gaussian", "apriltag"), default="gaussian")
    ap.add_argument("--model", type=Path, default=Path.home() / "pglpa_trials" / "scene_model_1201")
    ap.add_argument("--gt", type=int, default=0, help="the ground-truth webcam's index")
    a = ap.parse_args()
    m = methods.make(a.method)
    be = RealBackend(a.object, a.model, arm=a.arm, perception=a.perception, gt_cam=a.gt, seconds=a.seconds,
                     scenario=a.scenario, method=a.method, rep=a.rep, speed="push")
    if a.method in methods.PIPE or a.method.startswith(("llm", "vlm")):
        from pglpa import llm
        llm.warm()                                 # the trial's first decision must not pay for the first request
    be.until = be.now() + a.seconds                # the trial's clock starts now, not before the warm-up
    print("GO: launch the object", flush=True)
    r = api.run_trial(be, m.begin(be.robot), a.scenario, be.until, on_step=be.log_step)
    (Path(r["trial"]) / "result.json").write_text(json.dumps(r, indent=1))
    print(r["trial"], "acted" if r["acted"] else "no action", r.get("exec") or "", "| outcome:", r["outcome"],
          {True: "success", False: "FAIL", None: "?"}[r["success"]])
    with open(Path.home() / "pglpa_trials" / "real_trials.jsonl", "a") as f:
        f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
