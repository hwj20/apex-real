"""Picture of a resting scene model (12/1): the head's live photo, the model's Gaussians drawn from the same camera
(each a coloured ellipse-ish dot, back to front), and the collision proxies over the photo.

    PYTHONPATH=~/Documents/personal/pglpa $PY scripts/show_model.py ~/pglpa_trials/scene_model_1201 out.jpg
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path.home() / "xlr"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import scene_config                                     # noqa: E402
from pglpa.perception.apriltag import AprilTagPerception           # noqa: E402
from pglpa.perception.gaussian import SceneModel                   # noqa: E402


def proxy_points(geom, T, n=24):
    """Wireframe points of a proxy in W."""
    k, s = geom.kind, geom.size
    a = np.linspace(0, 2 * np.pi, n)
    if k == "box":
        c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
        E = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
        segs = [np.linspace(c[i], c[j], 8) for i, j in E]
    elif k == "cylinder":
        r, h = s
        segs = [np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)] for z in (-h, h)]
        segs += [np.linspace([r * np.cos(t), r * np.sin(t), -h], [r * np.cos(t), r * np.sin(t), h], 8)
                 for t in a[::4]]
    else:
        r = s[0]
        segs = [np.c_[r * np.cos(a), r * np.sin(a), np.zeros(n)], np.c_[r * np.cos(a), np.zeros(n), r * np.sin(a)]]
    return [seg @ T[:3, :3].T + T[:3, 3] for seg in segs]


def main():
    model_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    from xlerobot_api import client
    r = client.XLeRobot()
    r.head(0, 25, wait=True); time.sleep(0.8)                 # high enough for a standing bottle
    f = r.rgbdt(1280)
    K = np.asarray(f["K"], float)
    per = AprilTagPerception({}, scene_config.TABLE)
    per.update({**f, "t": 0.0})
    if per.T_WC is None:
        print("no table frame in the head view"); return 1
    T_CW = np.linalg.inv(per.T_WC)
    model = SceneModel.load(model_dir)
    photo = f["bgr"].copy()
    H, W = photo.shape[:2]
    render = np.full_like(photo, 30)
    pts, cols, rad = [], [], []
    for o in model.objects.values():
        P = o.mu @ o.T_rest[:3, :3].T + o.T_rest[:3, 3]
        pts.append(P); cols.append(o.rgb); rad.append(np.asarray(o.scale).reshape(len(P), -1).max(1))
    P = np.vstack(pts); C = np.vstack(cols); R = np.concatenate(rad)
    Pc = P @ T_CW[:3, :3].T + T_CW[:3, 3]
    order = np.argsort(-Pc[:, 2])                                  # far first
    for i in order:
        z = Pc[i, 2]
        if z <= 0.05:
            continue
        u, v = K[0, 0] * Pc[i, 0] / z + K[0, 2], K[1, 1] * Pc[i, 1] / z + K[1, 2]
        rr = max(1, int(K[0, 0] * R[i] / z))
        col = tuple(int(255 * c) for c in np.clip(C[i][::-1], 0, 1))
        cv2.circle(render, (int(u), int(v)), rr, col, -1, cv2.LINE_AA)
    for o in model.objects.values():
        for seg in proxy_points(o.geom, o.T_rest):
            q = seg @ T_CW[:3, :3].T + T_CW[:3, 3]
            uv = (q[:, :2] / q[:, 2:]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
            cv2.polylines(photo, [uv.astype(np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)
        c = o.T_rest[:3, 3] @ T_CW[:3, :3].T + T_CW[:3, 3]
        cv2.putText(photo, f"{o.label} ({o.geom.kind})", (int(K[0, 0] * c[0] / c[2] + K[0, 2]) - 60,
                    int(K[1, 1] * c[1] / c[2] + K[1, 2]) - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    for img, t in ((photo, "head photo + collision proxies"), (render, f"Gaussians only ({len(P)})")):
        cv2.putText(img, t, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
    cv2.imwrite(str(out), np.hstack([photo, render]))
    print("saved", out)


if __name__ == "__main__":
    sys.exit(main())
