"""Build the gaussian backend's scene model (plan §4.3, offline) from views of the RESTING scene, then (with
--label) name each object with the VLM and ask its physics ranges. Every view must see corner tags.

    # live, from the head camera at its current pose (nothing moves):
    PYTHONPATH=~/Documents/personal/pglpa $PY scripts/gaussian_build.py
    # live, turning the head through poses (pan,tilt in degrees; the head moves: someone present):
    ... scripts/gaussian_build.py --heads "-20,35;0,35;20,35"
    # a cluttered table (objects touch): the VLM's boxes split them, and name them
    ... scripts/gaussian_build.py --boxes
    # from a Pi recording of the resting scene (every 10th depth frame):
    ... scripts/gaussian_build.py --rec ~/pglpa_trials/scan_1128/d415

Output: --out (default ~/pglpa_trials/scene_model): objects.json + one .npz per object.
"""
from __future__ import annotations

import argparse

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "xlr"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import d415, scene_config                              # noqa: E402
from pglpa.perception.gaussian import SceneModel, vlm_boxes       # noqa: E402

OUT = Path.home() / "pglpa_trials" / "scene_model"


def live_frames(heads: str | None, width: int) -> list[dict]:
    from xlerobot_api import client
    r = client.XLeRobot()
    poses = [tuple(map(float, h.split(","))) for h in heads.split(";")] if heads else [None]
    out = []
    for hp in poses:
        if hp is not None:
            r.head(*hp, wait=True)
        for _ in range(2):                    # the first frame after a move may predate it
            f = r.rgbdt(width)
        if f["depth"] is None:
            print("no depth:", r.depth_why)
            continue
        out.append(f)
    return out


def central_view(frames: list[dict]) -> int:
    """The frame whose image centre is nearest the table top's centre (each frame's camera from the corner tags)."""
    from pglpa.perception.apriltag import AprilTagPerception
    best, k_best = np.inf, 0
    for k, f in enumerate(frames):
        per = AprilTagPerception({}, scene_config.TABLE)
        per.update({**f, "t": 0.0})
        if per.T_WC is None or per.support is None:
            continue
        c = np.r_[per.support.polygon.mean(0), 0.0]
        T_CW = np.linalg.inv(per.T_WC)
        q = T_CW[:3, :3] @ c + T_CW[:3, 3]
        K = np.asarray(f["K"], float)
        uv = q[:2] / q[2] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        d = np.hypot(*(uv - [K[0, 2], K[1, 2]]))
        if q[2] > 0 and d < best:
            best, k_best = d, k
    return k_best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", help='head poses "pan,tilt;pan,tilt" (moves the head)')
    ap.add_argument("--rec", type=Path, help="a Pi recording's d415 directory instead of live frames")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--label", action="store_true", help="name objects from crops with the VLM (needs the 8000 tunnel)")
    ap.add_argument("--boxes", action="store_true", help="objects from the VLM's boxes in the first view (a cluttered "
                    "table: touching objects); names come with them")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.rec:
        rec = d415.Recording(a.rec)
        frames = [f for k, f in enumerate(rec.frames(with_depth=True)) if k % a.every == 0 and f.get("depth") is not None]
    else:
        frames = live_frames(a.heads, a.width)
    print(len(frames), "views")
    if not a.rec:                                  # the raw views too: a trained 3DGS (v2, styx) is built from them
        fd = a.out / "frames"; fd.mkdir(parents=True, exist_ok=True)
        for k, f in enumerate(frames):
            np.savez_compressed(fd / f"{k:02d}.npz", bgr=f["bgr"], depth=f["depth"], K=np.asarray(f["K"], float),
                                **{x: np.asarray(f[x]) for x in ("depth_scale", "head") if x in f})
    mid = central_view(frames)                     # the view that looks at the table's middle (12/1: by list order,
    boxes = vlm_boxes(frames[mid]) if a.boxes else None   # the middle was a downward view cutting the objects off)
    if boxes:
        print("VLM:", [b[0] for b in boxes])
    model = SceneModel.build(frames, scene_config.TABLE, boxes=boxes, box_view=mid)
    # things on the table, of a size the arm deals with (12/2: with the head raised the monitor at the table's far
    # edge came in as an 'object', its fitted cylinder 2 m across)
    lo, hi = np.asarray(scene_config.TABLE.support_W).min(0), np.asarray(scene_config.TABLE.support_W).max(0)
    keep = {k: o for k, o in model.objects.items()
            if max(o.geom.size) < 0.25 and (lo <= o.T_rest[:2, 3]).all() and (o.T_rest[:2, 3] <= hi).all()}
    for k in set(model.objects) - set(keep):
        print("dropped", k, "(not a table-top object):", np.round(model.objects[k].geom.size, 2))
    model.objects = keep
    if boxes:
        from pglpa import llm
        for o in model.objects.values():
            ph = llm.physics_ranges(o.label)
            o.mass_range, o.friction_range = tuple(ph["mass"]), tuple(ph["friction"])
    elif a.label:
        from pglpa.perception.apriltag import AprilTagPerception
        tp = AprilTagPerception({}, scene_config.TABLE)
        tp.update({**frames[0], "t": 0.0})
        model.label(frames[0], tp.T_WC)
    model.save(a.out)
    for o in model.objects.values():
        print(o.id, o.label, o.geom.kind, [round(s, 3) for s in o.geom.size], "at", o.T_rest[:3, 3].round(3).tolist(),
              f"{len(o.mu)} Gaussians", {k: round(v * 1000, 1) for k, v in o.fit_rms.items()}, "mm")
    print("saved", a.out)


if __name__ == "__main__":
    main()
