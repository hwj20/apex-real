"""A resting scene's saved views (gaussian_build.py --out <dir>/frames) -> a gsplat training scene (12/1): camera poses
from the corner tags (W, the table frame: every view in one frame, no registration), an initial coloured point cloud
from the depth above and on the table. Writes <out>/images/*.jpg, cameras.json (K, c2w OpenCV axes), points.ply —
the layout ~/xlr/gs_train.py reads (on styx: ~/wanjing/gs).

    PYTHONPATH=~/Documents/personal/pglpa $PY scripts/gs_prep_table.py <out> <capture dir>... [--gt 0]
Several capture dirs (the base at different places: parallax the head alone cannot give) share W through the tags.
--gt: also the calibrated ground-truth webcam's view, undistorted to its pinhole K (another side of the objects).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import scene_config                                     # noqa: E402
from pglpa.perception.apriltag import AprilTagPerception           # noqa: E402

REACH = 0.25          # m around the table top kept for the initial points (the scene that matters)


def main():
    args = sys.argv[1:]
    gt_dev = None
    if "--gt" in args:
        i = args.index("--gt"); gt_dev = int(args[i + 1]); del args[i:i + 2]
    out, srcs = Path(args[0]), [Path(a) for a in args[1:]]
    (out / "images").mkdir(parents=True, exist_ok=True)
    cams, pts, cols = [], [], []
    for sw, p in [(k, q) for k, src in enumerate(srcs) for q in sorted((src / "frames").glob("*.npz"))]:
        z = np.load(p)
        f = {"bgr": z["bgr"], "K": z["K"], "depth": z["depth"], "t": 0.0}
        per = AprilTagPerception({}, scene_config.TABLE)
        per.update(f)
        if per.T_WC is None:
            print(p.name, "no table frame; skipped"); continue
        T, K = per.T_WC, z["K"]
        name = f"{len(cams):04d}.jpg"
        cv2.imwrite(str(out / "images" / name), z["bgr"])
        cams.append({"image": name, "K": K.tolist(), "w": z["bgr"].shape[1], "h": z["bgr"].shape[0], "c2w": T.tolist(),
                     "sweep": sw})                         # gs_train fits one rigid correction per sweep (base place)
        d = z["depth"]
        v, u = np.nonzero((d > 0.2) & (d < 3.0)); v, u = v[::4], u[::4]; zz = d[v, u]
        P = np.stack([(u - K[0, 2]) / K[0, 0] * zz, (v - K[1, 2]) / K[1, 1] * zz, zz], 1) @ T[:3, :3].T + T[:3, 3]
        lo, hi = per.support.polygon.min(0) - REACH, per.support.polygon.max(0) + REACH
        keep = (P[:, 0] > lo[0]) & (P[:, 0] < hi[0]) & (P[:, 1] > lo[1]) & (P[:, 1] < hi[1]) & (P[:, 2] > -0.05) & (P[:, 2] < 0.4)
        pts.append(P[keep]); cols.append(z["bgr"][v[keep], u[keep], ::-1])
    if gt_dev is not None:
        from pglpa import gt
        cal = json.loads(gt.CAL.read_text())
        Kg, dg = np.asarray(cal["K"], float), np.asarray(cal["dist"], float)
        cap = gt.open_cam(gt_dev)
        for _ in range(45):
            ok, img = cap.read()
        cap.release()
        und = cv2.undistort(img, Kg, dg)
        per = AprilTagPerception({}, scene_config.TABLE)
        per.update({"bgr": und, "K": Kg, "t": 0.0})
        if per.T_WC is not None:
            name = f"{len(cams):04d}.jpg"
            cv2.imwrite(str(out / "images" / name), und)
            cams.append({"image": name, "K": Kg.tolist(), "w": und.shape[1], "h": und.shape[0], "c2w": per.T_WC.tolist(),
                         "sweep": len(srcs)})
        else:
            print("gt camera: no table frame; left out")
    P, C = np.concatenate(pts), np.concatenate(cols)
    _, idx = np.unique(np.floor(P / 0.004).astype(np.int64), axis=0, return_index=True)   # one point per 4 mm voxel
    P, C = P[idx], C[idx]
    json.dump({"frames": cams, "world": "W: the table frame from the corner tags (z up, metres)"},
              open(out / "cameras.json", "w"))
    with open(out / "points.ply", "w") as fh:
        fh.write(f"ply\nformat ascii 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for q, c in zip(P, C):
            fh.write(f"{q[0]:.4f} {q[1]:.4f} {q[2]:.4f} {c[0]} {c[1]} {c[2]}\n")
    print(f"{len(cams)} views, {len(P)} initial points -> {out}")


if __name__ == "__main__":
    main()
