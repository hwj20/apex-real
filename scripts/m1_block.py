"""M1, the arm as the methods use it (12/1): one real BLOCK from the folded rest to a point on the table near the drop
edge through the same Executor S1 uses, then back. From the servo readings (20 Hz): command -> first motion, and
-> the joints settled at the goal. -> ~/pglpa_trials/m1_block_<time>.json with the fitted ARM_START / ARM_SPEED that
skills.t_move models (t = ARM_START + distance(rest, point) / ARM_SPEED).

    PYTHONPATH=~/Documents/personal/pglpa $PY scripts/m1_block.py [--point 0.33,-0.27] [--arm right]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "xlr"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import exec as X, skills                                  # noqa: E402
from pglpa.types import Action                                       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--point", default="0.33,-0.27")
    ap.add_argument("--arm", default="right")
    ap.add_argument("--robot", type=Path, default=Path.home() / "pglpa_trials" / "robot_pose_1201.json")
    a = ap.parse_args()
    from xlerobot_api import client
    r = client.XLeRobot()
    j = json.loads(a.robot.read_text())
    robot = skills.RobotPose(np.array(j["T_W_body"]), {k: np.array(v) for k, v in j["shoulders_W"].items()},
                             {k: np.array(v) for k, v in j["rest_W"].items()})
    p = [*map(float, a.point.split(",")), skills.BARRIER_HALF[2]]
    act = Action("BLOCK", {"point": p}, skills.t_move(robot, a.arm, p), a.arm)
    if not skills.feasible(robot, act):
        print("no IK for", p); return 1
    log = []
    ex = X.Executor(r, log=log.append)
    t0 = time.time()
    ex.start(act, robot, lambda: True, timeout=3.0)
    ex.thread.join(15)
    reads = [(x["t"], np.array([x["read"][k] for k in sorted(x["read"]) if k != "gripper"])) for x in log if "read" in x]
    sent = next(x["t"] for x in log if x.get("cmd") == "pose")
    q0 = reads[0][1]
    moved = next((t for t, q in reads if np.abs(q - q0).max() > 0.5), None)
    # settled: the first reading after which no joint moves more than 0.5 deg over the next 0.3 s
    settle = None
    for i, (t, q) in enumerate(reads):
        later = [qq for tt, qq in reads[i:] if tt - t <= 0.3]
        if moved and t > moved and len(later) > 3 and max(np.abs(qq - q).max() for qq in later) < 0.5:
            settle = t
            break
    dist = float(np.linalg.norm(np.asarray(p) - robot.rest_W[a.arm]))
    out = {"point": p, "arm": a.arm, "distance_m": dist, "start_s": None if moved is None else moved - sent,
           "reach_s": None if settle is None else settle - sent, "result": ex.result, "log": log,
           "model_before": {"ARM_START": skills.ARM_START, "ARM_SPEED": skills.ARM_SPEED,
                            "t_move": skills.t_move(robot, a.arm, p)}}
    if moved and settle:
        out["fit"] = {"ARM_START": round(moved - sent, 3), "ARM_SPEED": round(dist / (settle - moved), 3)}
    path = Path.home() / "pglpa_trials" / f"m1_block_{time.strftime('%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"distance {dist:.3f} m, first motion {out['start_s']}, settled {out['reach_s']}, fit {out.get('fit')}, "
          f"model said {out['model_before']['t_move']:.2f} s -> {path}")


if __name__ == "__main__":
    sys.exit(main())
