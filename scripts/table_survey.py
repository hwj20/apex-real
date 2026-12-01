"""Measure the table with the cameras instead of a tape (11/29): the corner tags' centres and yaws, and the table
top's outline, in W (origin tag 0's centre, x toward tag 1). Writes ~/pglpa_trials/table_survey_<time>.json and
prints the TABLE line for pglpa/scene_config.py.

    PYTHONPATH=~/Documents/personal/pglpa $PY scripts/table_survey.py                 # the head where it is
    ... scripts/table_survey.py --heads "-20,35;0,35;20,35"                         # more views (the head moves)
Every view must see tag 0 and at least one more corner tag; more views and more tags per view -> better.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path.home() / "xlr"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import scene_config                                     # noqa: E402
from pglpa.perception import survey                                # noqa: E402
from pglpa.perception.apriltag import AprilTagPerception           # noqa: E402

OUT = Path.home() / "pglpa_trials"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", help='head poses "pan,tilt;..." (moves the head)')
    ap.add_argument("--per", type=int, default=3, help="frames per head pose")
    ap.add_argument("--gt", type=int, default=None, help="also the ground-truth webcam (its /dev/video index, "
                    "calibrated): its views join the fit, corners undistorted with its intrinsics")
    a = ap.parse_args()
    from xlerobot_api import client
    r = client.XLeRobot()
    per = AprilTagPerception({}, scene_config.TABLE)
    poses = [tuple(map(float, h.split(","))) for h in a.heads.split(";")] if a.heads else [None]
    frames, views = [], []
    for hp in poses:
        if hp is not None:
            r.head(*hp, wait=True)
            time.sleep(0.8)
        for _ in range(a.per):
            f = r.rgbdt(1280)
            pix = {}
            per.detect(f["bgr"], np.asarray(f["K"], float), pix)
            seen = sorted(i for i in pix if i in survey.TABLE_IDS)
            print(f"head {hp}: corner tags {seen}")
            if 0 in seen and len(seen) >= 2:
                frames.append(f)
                views.append({"K": np.asarray(f["K"], float), "pix": {i: pix[i] for i in seen}})
    if a.gt is not None:                                           # 12/1: tags the head cannot see (its own wrist)
        import json as _j
        from pglpa import gt
        cal = _j.loads(gt.CAL.read_text())
        Kg, dg = np.asarray(cal["K"], float), np.asarray(cal["dist"], float)
        cap = gt.open_cam(a.gt)
        for _ in range(45):                                        # 1.5 s: its exposure and gain settle
            cap.read()
        for _ in range(a.per):
            ok, img = cap.read()
            pix = {}
            per.detect(img, Kg, pix)
            seen = sorted(i for i in pix if i in survey.TABLE_IDS)
            print(f"gt camera {a.gt}: corner tags {seen}")
            if 0 in seen and len(seen) >= 2:
                und = {i: cv2.undistortPoints(np.asarray(pix[i], np.float64).reshape(-1, 1, 2), Kg, dg, P=Kg).reshape(-1, 2)
                       for i in seen}
                views.append({"K": Kg, "pix": und})
        cap.release()
    if not views:
        print("no view saw tag 0 and another corner tag"); return 1
    res = survey.corners(views, scene_config.TABLE.tag_size)
    outline = None
    try:
        outline = survey.outline(frames, res["T_WC"])
    except ValueError as e:
        print("outline:", e)
    tags = {i: (round(x, 4), round(y, 4), round(float(np.degrees(t)), 2)) for i, (x, y, t) in res["tags"].items()}
    print(f"{res['n_views']} views, reprojection rms {res['rms_px']:.2f} px")
    for i, t in sorted(tags.items()):
        print(f"  tag {i}: x {t[0]:+.4f} m  y {t[1]:+.4f} m  yaw {t[2]:+.2f} deg")
    ids = sorted(tags)
    for k, i in enumerate(ids):                                    # the sides, as a sanity check against the table
        j = ids[(k + 1) % len(ids)]
        print(f"  tag {i} -> tag {j}: {np.hypot(tags[j][0] - tags[i][0], tags[j][1] - tags[i][1]) * 1000:.1f} mm")
    out = {"time": time.strftime("%m%d_%H%M%S"), "corners_W": tags, "rms_px": res["rms_px"],
           "n_views": res["n_views"], "support_W": None if outline is None else outline.round(4).tolist()}
    if outline is not None:
        print(f"  table top: {len(outline)}-point outline, area {cv2.contourArea(outline.astype(np.float32)):.3f} m^2, "
              f"x {outline[:, 0].min():+.3f}..{outline[:, 0].max():+.3f}, y {outline[:, 1].min():+.3f}..{outline[:, 1].max():+.3f}")
    path = OUT / f"table_survey_{out['time']}.json"
    path.write_text(json.dumps(out, indent=1))
    print("saved", path)
    print("\nscene_config.TABLE =")
    print(f"TableSpec(tag_size={scene_config.TABLE.tag_size}, edge_offset={scene_config.TABLE.edge_offset},\n"
          f"          corners_W={tags},\n          support_W={out['support_W']})")


if __name__ == "__main__":
    sys.exit(main())
