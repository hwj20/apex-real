"""Label E1 trials from their overhead-camera frames -> outcome.json (+ outcome.png: the track on the table).

    PYTHONPATH=~/Documents/personal/pglpa $PY scripts/e1_label.py ~/pglpa_trials/trial_* [--force]

Needs the camera's intrinsics (scripts/calib_cam.py). A trial that already has an operator-written outcome.json is
left alone unless --force.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import gt, scene_config                          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trials", nargs="+", type=Path)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for d in a.trials:
        out = d / "outcome.json"
        if out.exists() and not a.force and json.loads(out.read_text()).get("source") != "gt_cam_auto":
            print(d.name, "has an operator outcome; skipped"); continue
        meta = json.loads((d / "meta.json").read_text())
        obj = scene_config.id_of(meta["object"])
        spec = next(s for s in scene_config.OBJECTS.values() if s.label == meta["object"])
        try:                                               # markerless: the object found by what moved (12/1)
            T, p, per = gt.blob_track(d / "gt_cam", scene_config.TABLE, gt.rolling_height(spec.geom))
        except ValueError as e:
            print(d.name, e); continue
        P = {obj: p}
        rad = {scene_config.body_id(i): s.geom.radius_xy() for i, s in scene_config.OBJECTS.items()}
        res = gt.label(T, P, obj, per.support, rad)
        res["seen_frac"] = float(np.mean(~np.isnan(P[obj][:, 0])))
        out.write_text(json.dumps(res, indent=1))
        plot(d / "outcome.png", P, obj, per.support, res)
        print(d.name, res["event"], res["t"], f"seen {res['seen_frac']:.0%}")


def plot(path, P, obj, support, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    poly = np.vstack([support.polygon, support.polygon[:1]])
    ax.plot(poly[:, 0], poly[:, 1], "k-", lw=1)
    for k, p in P.items():
        ax.plot(p[:, 0], p[:, 1], "-" if k == obj else ":", lw=1.5 if k == obj else 1, label=k)
    if res.get("pos"):
        ax.plot(*res["pos"][:2], "rx", ms=10)
    ax.set_aspect("equal"); ax.legend(fontsize=7); ax.set_title(f"{res['event']}", fontsize=9)
    fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
