"""Replay recorded real trials through today's perception and rollouts, without the robot: at every recorded frame,
what does the do-nothing rollout say?   python scripts/real_replay.py <trial dir> [...] --model <scene model> --object g2

Prints, per trial, the launched object's speed, its estimated deceleration, and the predicted harm over time.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import graph, scene_config, stage1                    # noqa: E402
from pglpa.perception.gaussian import GaussianPerception, SceneModel   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("trials", nargs="+", type=Path)
ap.add_argument("--model", type=Path, default=Path.home() / "pglpa_trials" / "scene_model_1202_can")
ap.add_argument("--object", default="g2")
a = ap.parse_args()
W = graph.Weights(ask=lambda x, y: 1.0)                          # physics only: every interaction counts
for d in a.trials:
    per = GaussianPerception(SceneModel.load(a.model), scene_config.TABLE)
    rows, t0 = [], None
    for f in sorted((d / "rgbd").glob("*.npz")):
        z = np.load(f)
        fr = {"bgr": cv2.imdecode(z["jpg"], cv2.IMREAD_COLOR), "depth": z["depth_mm"] / 1000.0, "K": z["K"],
              "t": float(z["t"]), "head": z["head"]}
        b = per.update(fr)
        t0 = fr["t"] if t0 is None else t0
        o = next((o for o in b.objects if o.id == a.object), None)
        if o is None:
            continue
        sub = graph.risk_graph(b, W)
        p = tau = float("nan")
        if sub.triggered:
            scr = stage1.screen(b, sub, W, None)
            p, tau = scr.p_null, scr.tau
        rows.append((fr["t"] - t0, o.p[1], float(np.linalg.norm(o.v[:2])), o.decel[0], o.decel[1], p, tau))
    print(f"--- {d.name}")
    print("   t      y    speed  decel (std)     harm  in")
    for r in rows[::2]:
        dec = f"{r[3]:+.3f} ({r[4]:.3f})" if np.isfinite(r[3]) else "   -          "
        harm = f"{r[5]:4.0%}  {r[6]:.1f} s" if np.isfinite(r[5]) else "  -"
        print(f"  {r[0]:5.2f} {r[1]:+.2f}  {r[2]:.2f}   {dec}   {harm}")
