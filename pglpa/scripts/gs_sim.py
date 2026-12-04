"""The 3DGS objects in MuJoCo (12/1): each object cut from the trained splat (gs_objects.py) becomes a free body whose
collision mesh is the convex hull of its opaque Gaussian centres (MuJoCo builds the hull from the vertices); the
table is the surveyed top. The can gets a push toward the drop edge and the run is drawn from the head camera's pose.
Writes <out>.mp4 and <out>.jpg (a strip of frames).

    MUJOCO_GL=egl PYTHONPATH=~/Documents/personal/pglpa $PY scripts/gs_sim.py <objects dir> <a capture frame .npz> <out>
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import scene_config                                     # noqa: E402
from pglpa.perception.apriltag import AprilTagPerception           # noqa: E402

TABLE_H = 0.74
MASS = {"can": 0.015, "default": 0.4}       # kg: the empty can launched today; others as the VLM's ranges' middle
PUSH = 0.6                                   # m/s toward the drop edge (-y in W, the robot's side)


def hull_vertices(z, proxy=None, n=1200):
    """Centres of the solid, small splats (the long thin ones are view-starved needles, not surface), completed where
    no camera looked: the side on the table and the back. A body of revolution (the proxy fit says cylinder or
    sphere) is revolved about its axis — the bottle keeps its neck, the can gets its round section — and every
    object keeps its footprint on the table (z = 0 in W), which the cameras cannot see."""
    P = z["means"][(z["opacity"] > 0.5) & (z["scales"].max(1) < 0.008)]
    if proxy is not None and proxy[0] in ("cylinder", "sphere"):
        T = proxy[1]
        Q = (P - T[:3, 3]) @ T[:3, :3]                                 # proxy frame: axis = z
        r, zz = np.hypot(Q[:, 0], Q[:, 1]), Q[:, 2]
        # the radius profile along the axis, 5 mm slices, the 75th percentile (splats spread a little off the
        # surface; the outermost ones would fatten it), then that profile revolved
        edges = np.arange(zz.min(), zz.max() + 0.005, 0.005)
        prof = [(0.5 * (a + b), np.percentile(r[(zz >= a) & (zz < b)], 75)) for a, b in zip(edges[:-1], edges[1:])
                if ((zz >= a) & (zz < b)).sum() >= 5]
        ang = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        Q = np.array([[rr * np.cos(t), rr * np.sin(t), zc] for zc, rr in prof for t in ang])
        P = Q @ T[:3, :3].T + T[:3, 3]
    P = P[P[:, 2] > 0]
    foot = P[P[:, 2] < 0.004].copy(); foot[:, 2] = 0.0
    P = np.vstack([P, foot])
    if len(P) > n:
        P = P[np.random.default_rng(0).choice(len(P), n, replace=False)]
    return P


def main():
    objdir, frame, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    model = Path(sys.argv[4]) if len(sys.argv) > 4 else None             # the scene model: each object's proxy
    proxies = {}
    if model is not None:
        import json
        for o in json.loads((model / "objects.json").read_text()):
            proxies[o["id"]] = (o["geom"][0], np.load(model / f"{o['id']}.npz")["T_rest"])
    sup = np.asarray(scene_config.TABLE.support_W, float)
    lo, hi = sup.min(0), sup.max(0); c = (lo + hi) / 2; h = (hi - lo) / 2
    assets, bodies, can = [], [], None
    for f in sorted(objdir.glob("*.npz")):
        z = np.load(f)
        label = str(z["label"])
        P = hull_vertices(z, proxies.get(f.stem)); P[:, 2] += 0.001  # in W: z = 0 is the table top
        ctr = P.mean(0)
        rgb = z["rgb"].mean(0)
        assets.append(f'<mesh name="m_{f.stem}" vertex="{" ".join(f"{v:.4f}" for v in (P - ctr).ravel())}"/>')
        mass = MASS["can"] if "can" in label else MASS["default"]
        bodies.append(f'<body name="{f.stem}" pos="{ctr[0]:.4f} {ctr[1]:.4f} {ctr[2]:.4f}"><freejoint name="j_{f.stem}"/>'
                      f'<geom type="mesh" mesh="m_{f.stem}" mass="{mass}" condim="6" friction="0.3 0.005 0.0001" '
                      f'rgba="{rgb[0]:.2f} {rgb[1]:.2f} {rgb[2]:.2f} 1"/></body>')
        if "can" in label:
            can = (f.stem, P - ctr)
        print(f.stem, label, len(P), "hull vertices, extent", np.round(np.ptp(P, 0), 3))
    z = np.load(frame)
    per = AprilTagPerception({}, scene_config.TABLE); per.update({"bgr": z["bgr"], "K": z["K"], "depth": z["depth"], "t": 0.0})
    T = per.T_WC; R = T[:3, :3] @ np.diag([1, -1, -1])                 # OpenCV camera -> MuJoCo camera axes
    q = np.empty(4); mujoco.mju_mat2Quat(q, R.ravel())
    K = z["K"]; Hh, Ww = z["bgr"].shape[:2]; fovy = math.degrees(2 * math.atan(Hh / 2 / K[1, 1]))
    xml = (f'<mujoco><option timestep="0.001"/><visual><global offwidth="{Ww}" offheight="{Hh}"/></visual>'
           f'<asset>{"".join(assets)}</asset><worldbody><light pos="0.3 0 2" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>'
           f'<geom type="plane" pos="0 0 {-TABLE_H}" size="5 5 0.1" rgba="0.45 0.45 0.5 1"/>'
           f'<geom type="box" pos="{c[0]} {c[1]} -0.02" size="{h[0]} {h[1]} 0.02" rgba="0.82 0.68 0.5 1" friction="0.3 0.005 0.0001"/>'
           f'<camera name="head" pos="{T[0, 3]} {T[1, 3]} {T[2, 3]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}" fovy="{fovy}"/>'
           f'{"".join(bodies)}</worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    if can:
        j = m.joint(f"j_{can[0]}"); r = float(np.ptp(can[1][:, 2]) / 2)
        d.qvel[j.dofadr[0]:j.dofadr[0] + 6] = [0, -PUSH, 0, PUSH / r, 0, 0]   # rolling toward -y about the x axis
    ren = mujoco.Renderer(m, Hh, Ww)
    vw = cv2.VideoWriter(str(out.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 30, (Ww, Hh))
    frames, t_end = [], 1.6
    names = [f.stem for f in sorted(objdir.glob("*.npz"))]
    pos0 = np.array([d.body(n).xpos.copy() for n in names])
    track = []                                           # per drawn frame: every body's (pos, quat wxyz) in W
    while d.time < t_end:
        mujoco.mj_step(m, d)
        if len(frames) < int(d.time * 30):
            ren.update_scene(d, camera="head"); img = cv2.cvtColor(ren.render(), cv2.COLOR_RGB2BGR)
            cv2.putText(img, f"MuJoCo, 3DGS meshes  t = {d.time:.2f} s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            vw.write(img); frames.append(img)
            track.append([np.r_[d.body(n).xpos, d.body(n).xquat] for n in names])
    vw.release(); ren.close()
    np.savez(out.with_suffix(".poses.npz"), names=np.array(names), pos0=pos0, track=np.array(track), T_WC=T, K=K,
             size=np.array([Ww, Hh]), fps=30)               # for drawing the run with the splat (gs_play.py, styx)
    pick = [frames[i] for i in np.linspace(0, len(frames) - 1, 6).astype(int)]
    cv2.imwrite(str(out.with_suffix(".jpg")), np.vstack([np.hstack([cv2.resize(p, (640, 360)) for p in pick[:3]]),
                                                         np.hstack([cv2.resize(p, (640, 360)) for p in pick[3:]])]))
    if can:
        print("can at the end:", np.round(d.body(can[0]).xpos, 3))
    print("saved", out.with_suffix(".mp4"), out.with_suffix(".jpg"))


if __name__ == "__main__":
    main()
