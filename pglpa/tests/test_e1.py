"""E1's chain end to end without the robot: a block slides toward the table edge (truth: MuJoCo, nominal physics);
its tags are rendered into a recording in the Pi's format at 30 Hz; replay -> predictions -> evaluate against the
truth's fall time and place."""
import json

import cv2
import numpy as np

from pglpa import d415, e1
from pglpa.perception.apriltag import AprilTagPerception, ObjectSpec, TableSpec
from pglpa.sim import rollout
from pglpa.types import CollisionProxy, ObjectBelief, SceneBelief, SupportSurface
from test_core import _render_tag

CORNERS = {0: (0.0, 0.0), 1: (0.9, 0.0), 2: (0.9, 0.6), 3: (0.0, 0.6)}
K = np.array([[910.0, 0, 640], [0, 910.0, 360], [0, 0, 1]])
GEOM = CollisionProxy("box", (0.025, 0.025, 0.025))


def camera():
    eye, at = np.array([-0.6, 0.3, 0.55]), np.array([0.45, 0.3, 0.0])
    z = (at - eye) / np.linalg.norm(at - eye)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    T = np.eye(4); T[:3, :3] = np.column_stack([x, np.cross(z, x), z]); T[:3, 3] = eye
    return np.linalg.inv(T)


def test_e1_replay_predicts_the_fall(tmp_path):
    # truth: the block enters at (0.15, 0.3) sliding +x at 1.0 m/s on a slippery top (mu 0.05); the support is the tag map's polygon
    sup = SupportSurface("table", np.array([[-0.06, -0.06], [0.96, -0.06], [0.96, 0.66], [-0.06, 0.66]]))
    T0 = np.eye(4); T0[:3, 3] = [0.15, 0.3, 0.025]
    true = ObjectBelief("tag10", "wooden block", T0, np.r_[1.0, 0, 0, 0, 0, 0], np.eye(12) * 1e-8, GEOM,
                        (0.02, 0.02), (0.05, 0.05))
    R = rollout.run(SceneBelief(0.0, [true], [sup]), ["tag10"], n=1, horizon=3.0, nominal=True)
    fall = [e for e in R.events[0] if e.kind == "fall"][0]
    track, times = R.tracks["tag10"][0], R.times
    # the recording: 30 Hz colour, 1.0 s before the block appears (it is off the table, unseen), 1.5 s after
    T_CW = camera()
    base = np.full((720, 1280, 3), 128, np.uint8)
    for i, (x, y) in CORNERS.items():
        M = np.eye(4); M[:3, 3] = [x, y, 0.0]; _render_tag(base, K, T_CW @ M, i, 0.08)
    d = tmp_path / "d415"; d.mkdir()
    (d / "meta.json").write_text(json.dumps({"color_K": K.tolist(), "color_size": [1280, 720], "depth_K": [1, 1, 0, 0],
                                             "depth_size": [848, 480], "depth_to_color": [0, 0, 0], "depth_scale": 0.001}))
    t_pi0, rows = 1000.0, []
    for k, t in enumerate(np.arange(-1.0, 1.5, 1 / 30)):
        img = base.copy()
        if t >= 0:
            p = track[int(np.searchsorted(times, t))]
            M = np.eye(4); M[:3, 3] = p + [0, 0, 0.025]
            _render_tag(img, K, T_CW @ M, 10, 0.04)
        cv2.imwrite(str(d / f"c_{k:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append({"kind": "c", "k": k, "t": t_pi0 + t, "head": [0, 0], "odometry": [0, 0, 0]})
    (d / "frames.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    per = AprilTagPerception({10: ObjectSpec("wooden block", GEOM, 0.04, tag_offset=(0, 0, 0.025),
                                             mass_range=(0.015, 0.025), friction_range=(0.04, 0.06))},
                             TableSpec(0.08, 0.06, CORNERS))
    res = e1.replay(d415.Recording(d), per, "tag10", n=16)
    assert res["entry_t"] is not None and abs(res["entry_t"] - t_pi0) < 0.05
    off = 0.25                                              # the Pi's clock runs 0.25 s ahead of the workstation
    (tmp_path / "meta.json").write_text(json.dumps({"clock_offset": off}))
    (tmp_path / "outcome.json").write_text(json.dumps({"event": "fall", "t": t_pi0 - off + fall.t,
                                                        "pos": list(fall.pos[:2])}))
    e1.save(tmp_path / "replay_apriltag" / "predictions.json", res)
    T = e1.evaluate([tmp_path], "apriltag")
    print({h: {k: v for k, v in t.items() if k != "rows"} for h, t in T.items()}, "truth fall", fall.t)
    for h in e1.HORIZONS:
        assert T[h]["lost"] == 0 and T[h]["accuracy"] == 1.0
    assert T[1.0]["dtau_median_s"] < 0.15 and T[1.0]["dpos_median_cm"] < 5


def test_gt_labels_the_fall_from_an_overhead_camera(tmp_path):
    """The overhead camera's frames (60 Hz, looking straight down from 1.5 m) of the same sliding block give its fall
    time and place to within a frame."""
    from pglpa import gt
    from pglpa.perception.apriltag import TableSpec
    sup = SupportSurface("table", np.array([[-0.06, -0.06], [0.96, -0.06], [0.96, 0.66], [-0.06, 0.66]]))
    T0 = np.eye(4); T0[:3, 3] = [0.15, 0.3, 0.025]
    true = ObjectBelief("tag10", "wooden block", T0, np.r_[1.0, 0, 0, 0, 0, 0], np.eye(12) * 1e-8, GEOM,
                        (0.02, 0.02), (0.05, 0.05))
    R = rollout.run(SceneBelief(0.0, [true], [sup]), ["tag10"], n=1, horizon=1.6, nominal=True)
    fall = [e for e in R.events[0] if e.kind == "fall"][0]
    track = R.tracks["tag10"][0]
    Kg = np.array([[700.0, 0, 640], [0, 700.0, 360], [0, 0, 1]])
    T_WC = np.eye(4); T_WC[:3, :3] = np.diag([1.0, -1.0, -1.0]); T_WC[:3, 3] = [0.45, 0.3, 1.5]   # straight down
    T_CW = np.linalg.inv(T_WC)
    base = np.full((720, 1280, 3), 128, np.uint8)
    for i, (x, y) in CORNERS.items():
        M = np.eye(4); M[:3, 3] = [x, y, 0.0]; _render_tag(base, Kg, T_CW @ M, i, 0.08)
    d = tmp_path / "gt_cam"; d.mkdir()
    t_ws = 5000.0
    for t in np.arange(0.0, 1.6, 1 / 60):
        img = base.copy()
        p = track[min(int(np.searchsorted(R.times, t)), len(track) - 1)]
        if p[2] > -0.05:                                   # still in view near the table top
            M = np.eye(4); M[:3, 3] = p + [0, 0, 0.025]; _render_tag(img, Kg, T_CW @ M, 10, 0.04)
        cv2.imwrite(str(d / f"{t_ws + t:.4f}.jpg"), img)
    objs = {10: ObjectSpec("wooden block", GEOM, 0.04, tag_offset=(0, 0, 0.025))}
    T, P, per = gt.tracks(d, objs, TableSpec(0.08, 0.06, CORNERS), {"K": Kg.tolist(), "dist": [0] * 5})
    res = gt.label(T, P, "tag10", per.support, {"tag10": GEOM.radius_xy()})
    print(res["event"], res["t"] - t_ws, "truth", fall.t, res["pos"], fall.pos)
    assert res["event"] == "fall" and abs(res["t"] - t_ws - fall.t) < 2 / 60
    assert np.linalg.norm(np.subtract(res["pos"][:2], fall.pos[:2])) < 0.03
