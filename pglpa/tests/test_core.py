"""Key tests (no robot): the risk graph's edge times, rollouts against the analytic fall time and a blocking arm,
AprilTag poses on synthetic images, and the pipeline's dismissal of a benign case."""
import math

import cv2
import numpy as np
import pytest

from pglpa import graph, skills, stage1
from pglpa.perception.apriltag import DICT, AprilTagPerception, ObjectSpec, TableSpec
from pglpa.sim import rollout
from pglpa.types import CollisionProxy, ObjectBelief, SceneBelief, SupportSurface

TABLE = SupportSurface("table", np.array([[0, 0], [1.2, 0], [1.2, 0.6], [0, 0.6]], float))
COV = np.diag([0.005 ** 2] * 3 + [np.radians(2) ** 2] * 3 + [0.03 ** 2] * 3 + [0.1 ** 2] * 3)


def ball(v=(0.5, 0, 0), p=(0.3, 0.3), r=0.033, label="egg"):
    T = np.eye(4); T[:3, 3] = [p[0], p[1], r]
    return ObjectBelief("b", label, T, np.r_[v, 0, 0, 0], COV, CollisionProxy("sphere", (r,)), (0.05, 0.06), (0.5, 0.8))


def robot_at_far_end():
    Tb = np.eye(4); Tb[:3, :3] = [[-1, 0, 0], [0, -1, 0], [0, 0, 1]]; Tb[:3, 3] = [1.45, 0.3, -0.75]
    return skills.RobotPose.from_mount(Tb, {"left": (0.071, 0.221, 0.752), "right": (0.071, -0.221, 0.752)},
                                       {"left": np.array([0.22, 0.2, 0.85]), "right": np.array([0.22, -0.2, 0.85])})


def test_fall_edge_time_matches_geometry():
    g = graph.risk_graph(SceneBelief(0, [ball()], [TABLE]), graph.Weights(ask=lambda a, b: 1.0))
    assert g.edges[0].kind == "fall" and g.edges[0].tau == pytest.approx(1.8, abs=1e-6)


def test_rollout_predicts_the_fall_near_the_analytic_time():
    R = rollout.run(SceneBelief(0, [ball()], [TABLE]), ["b"], n=1, horizon=3.0, nominal=True)
    falls = [e for e in R.events[0] if e.kind == "fall"]
    assert falls and falls[0].t == pytest.approx(1.8, abs=0.1)


def robot_beside_the_path():
    """The robot at the table's side edge facing across it (body x = W +y): its arm, lowered along shoulder ->
    target, crosses the ball's path. Head-on (robot_at_far_end) the arm lies at ~45 deg to the path and deflects the
    ball off the table instead (p_harm ~0.5, 11/27): the arm cannot be laid across a path coming straight at it."""
    Tb = np.eye(4); Tb[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]; Tb[:3, 3] = [1.0, -0.2, -0.75]
    return skills.RobotPose.from_mount(Tb, {"left": (0.071, 0.221, 0.752), "right": (0.071, -0.221, 0.752)},
                                       {"left": np.array([0.22, 0.2, 0.85]), "right": np.array([0.22, -0.2, 0.85])})


def test_a_barrier_at_the_edge_keeps_the_ball_on_the_table():
    b = SceneBelief(0, [ball(p=(0.3, 0.12))], [TABLE])
    W = graph.Weights(ask=lambda a, c: 1.0)
    s = stage1.screen(b, graph.risk_graph(b, W), W, robot_beside_the_path())
    assert s.p_null > 0.9 and s.candidates
    assert min(o.p_harm for _, o in s.candidates) < 0.2


def test_benign_fall_is_dismissed_by_the_graph():
    W = graph.Weights(ask=lambda a, c: 0.1)            # the language model's judgment of a tennis ball falling
    g = graph.risk_graph(SceneBelief(0, [ball(label="tennis ball")], [TABLE]), W)
    assert not g.triggered


def _render_tag(img, K, T_CT, tag_id, size):
    """Draw the tag into img by the homography of its square under pose T_CT (camera from tag)."""
    px = 400
    m = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICT), tag_id, px, borderBits=1)
    pad = 60
    src = cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    h = size / 2 * (px + 2 * pad) / px
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    P = (T_CT[:3, :3] @ obj.T).T + T_CT[:3, 3]
    uv = (K @ P.T).T; uv = uv[:, :2] / uv[:, 2:]
    S = np.float32([[0, 0], [src.shape[1], 0], [src.shape[1], src.shape[0]], [0, src.shape[0]]])
    H = cv2.getPerspectiveTransform(S, uv.astype(np.float32))
    warped = cv2.warpPerspective(src, H, (img.shape[1], img.shape[0]), borderValue=0, flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full_like(src, 255), H, (img.shape[1], img.shape[0])) > 0
    img[mask] = warped[mask][:, None] if img.ndim == 3 else warped[mask]


def test_apriltag_table_frame_and_object_pose():
    K = np.array([[455.0, 0, 320], [0, 455.0, 180], [0, 0, 1]])
    # a camera like the robot's head: 0.55 m above the table top, 0.6 m back from its near edge, looking at its centre
    eye, at = np.array([-0.6, 0.3, 0.55]), np.array([0.45, 0.3, 0.0])
    z = (at - eye) / np.linalg.norm(at - eye)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    T_WC = np.eye(4); T_WC[:3, :3] = np.column_stack([x, np.cross(z, x), z]); T_WC[:3, 3] = eye
    T_CW = np.linalg.inv(T_WC)
    K = np.array([[910.0, 0, 640], [0, 910.0, 360], [0, 0, 1]])        # the D415 colour at 1280 x 720
    img = np.full((720, 1280, 3), 128, np.uint8)
    corners = {0: (0.0, 0.0), 1: (0.9, 0.0), 2: (0.9, 0.6), 3: (0.0, 0.6)}
    for i, (x, y) in corners.items():
        T_WT = np.eye(4); T_WT[:3, 3] = [x, y, 0.0]
        _render_tag(img, K, T_CW @ T_WT, i, 0.08)
    obj = np.eye(4); obj[:3, 3] = [0.45, 0.3, 0.06]                  # the object's tag on its top, 6 cm up
    _render_tag(img, K, T_CW @ obj, 10, 0.04)
    per = AprilTagPerception({10: ObjectSpec("cup", CollisionProxy("cylinder", (0.04, 0.03)), 0.04,
                                             tag_offset=(0, 0, 0.03))}, TableSpec(0.08, 0.06, corners))
    b = per.update({"bgr": img, "K": K, "t": 0.0})
    assert per.support is not None
    for i, (x, y) in corners.items():                                 # the table frame itself
        assert np.linalg.norm(per.corner_W[i][:2] - [x, y]) < 0.01
    o = b.objects[0]
    assert np.linalg.norm(o.p - np.array([0.45, 0.3, 0.03])) < 0.01   # plan M0: static tag pose error < 1 cm


def test_stage2_repairs_a_barrier_off_the_path():
    """CEM from a BLOCK seed moved 4 cm off the ball's path finds a feasible barrier (harm <= DELTA) under a
    keep_on_support predicate."""
    from pglpa import stage2
    from pglpa.types import Predicate
    b = SceneBelief(0, [ball(v=(0.35, 0, 0), p=(0.3, 0.12))], [TABLE])        # tau ~2.5 s: room to search
    W = graph.Weights(ask=lambda a, c: 1.0)
    r = robot_beside_the_path()
    sub = graph.risk_graph(b, W)
    s = stage1.screen(b, sub, W, r)
    a0 = min((a for a, o in s.candidates if a.skill == "BLOCK"), key=lambda a: a.params["frac"])
    p = list(a0.params["point"]); p[1] -= 0.04          # 8 cm: outside a local search's reach in 5 iterations
    seed = stage2.action_of(a0, np.array(p[:2]), r)
    act, rec = stage2.synthesize(seed, [Predicate("keep_on_support", {"object": "egg"})], b, sub, W, r, s.tau,
                                 max_s=2.0)
    print(rec["iterations"], rec["seed"], rec["theta"])
    assert rec["found"] and rec["best"]["p_harm"] <= stage2.DELTA


def test_ball_by_colour_is_placed_on_the_table():
    """A tennis ball (no tag) found by colour: its centroid's ray met with z = r lands within 1 cm."""
    from pglpa.perception.apriltag import ColorSpec
    eye, at = np.array([-0.6, 0.3, 0.55]), np.array([0.45, 0.3, 0.0])
    z = (at - eye) / np.linalg.norm(at - eye)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    T_WC = np.eye(4); T_WC[:3, :3] = np.column_stack([x, np.cross(z, x), z]); T_WC[:3, 3] = eye
    T_CW = np.linalg.inv(T_WC)
    K = np.array([[910.0, 0, 640], [0, 910.0, 360], [0, 0, 1]])
    img = np.full((720, 1280, 3), 128, np.uint8)
    corners = {0: (0.0, 0.0), 1: (0.9, 0.0), 2: (0.9, 0.6), 3: (0.0, 0.6)}
    for i, (cx, cy) in corners.items():
        M = np.eye(4); M[:3, 3] = [cx, cy, 0.0]; _render_tag(img, K, T_CW @ M, i, 0.08)
    r, c = 0.0335, np.array([0.6, 0.2, 0.0335])
    pc = T_CW[:3, :3] @ c + T_CW[:3, 3]
    uv = (K @ pc)[:2] / pc[2]
    cv2.circle(img, tuple(np.round(uv).astype(int)), int(round(910 * r / pc[2])), (40, 220, 200), -1)   # BGR yellow-green
    per = AprilTagPerception({"tennis_ball": ColorSpec("tennis ball", CollisionProxy("sphere", (r,)), (25, 80, 80),
                                                       (45, 255, 255))}, TableSpec(0.08, 0.06, corners))
    b = per.update({"bgr": img, "K": K, "t": 0.0})
    o = b.by_id("tennis_ball")
    assert np.linalg.norm(o.p - c) < 0.01


def test_depth_cluster_finds_a_ball_and_a_box():
    """Depth ray-cast from the head camera (table plane, a 33.5 mm ball, a 5 cm cube): the baseline backend finds
    both, with the right primitive, within 1.5 cm."""
    from pglpa.perception.depth_cluster import DepthClusterPerception
    eye, at = np.array([-0.6, 0.3, 0.55]), np.array([0.45, 0.3, 0.0])
    z = (at - eye) / np.linalg.norm(at - eye)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    T_WC = np.eye(4); T_WC[:3, :3] = np.column_stack([x, np.cross(z, x), z]); T_WC[:3, 3] = eye
    T_CW = np.linalg.inv(T_WC)
    K = np.array([[910.0, 0, 640], [0, 910.0, 360], [0, 0, 1]])
    img = np.full((720, 1280, 3), 128, np.uint8)
    corners = {0: (0.0, 0.0), 1: (0.9, 0.0), 2: (0.9, 0.6), 3: (0.0, 0.6)}
    for i, (cx, cy) in corners.items():
        M = np.eye(4); M[:3, 3] = [cx, cy, 0.0]; _render_tag(img, K, T_CW @ M, i, 0.08)
    v, u = np.mgrid[0:720, 0:1280]
    dc = np.stack([(u - 640) / 910.0, (v - 360) / 910.0, np.ones_like(u, float)], -1)    # camera rays, z = 1
    dw = dc @ T_WC[:3, :3].T
    s = np.where(dw[..., 2] < 0, -eye[2] / dw[..., 2], np.inf)                           # the table plane
    ball, r = np.array([0.6, 0.2, 0.0335]), 0.0335
    oc = eye - ball
    bq = (dw * oc).sum(-1); cq = (oc ** 2).sum() - r ** 2; aq = (dw ** 2).sum(-1)
    disc = bq ** 2 - aq * cq
    sb = np.where(disc > 0, (-bq - np.sqrt(np.maximum(disc, 0))) / aq, np.inf)
    lo, hi = np.array([0.3, 0.35, 0.0]), np.array([0.35, 0.40, 0.05])                    # the cube
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - eye) / dw, (hi - eye) / dw
    tn, tf = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
    sx = np.where((tn < tf) & (tn > 0), tn, np.inf)
    depth = np.minimum(np.minimum(s, sb), sx)                                            # ray length per unit z
    depth = np.where(np.isfinite(depth), depth, 0.0)
    per = DepthClusterPerception(TableSpec(0.08, 0.06, corners))
    b = per.update({"bgr": img, "K": K, "t": 0.0, "depth": depth, "depth_dt": 0.0})
    kinds = {o.geom.kind: o for o in b.objects}
    assert set(kinds) == {"sphere", "box"}, [(o.geom, o.p) for o in b.objects]
    assert np.linalg.norm(kinds["sphere"].p - ball) < 0.015
    assert np.linalg.norm(kinds["box"].p[:2] - [0.325, 0.375]) < 0.015


def test_survey_finds_the_corner_tags_without_a_tape():
    import synth
    """Corner tags at unknown places and yaws, three head views: the joint fit puts them within 3 mm / 0.5 deg."""
    from pglpa.perception import survey
    from pglpa.perception.apriltag import AprilTagPerception, TableSpec
    truth = {0: (0.0, 0.0, 0.0), 1: (1.1, 0.0, 0.05), 2: (1.08, 0.72, -0.08), 3: (-0.02, 0.7, 0.1)}
    per = AprilTagPerception({}, TableSpec(0.08, 0.06))
    views = []
    for eye in ((0.55, -1.0, 1.0), (0.2, -1.1, 0.9), (0.9, -0.95, 1.1)):
        T_WC = synth.look_at(eye, (0.55, 0.35, 0.0))
        img = np.full((synth.H, synth.W, 3), 128, np.uint8)
        for i, (x, y, a) in truth.items():
            M = np.eye(4); M[:3, :3] = survey._yaw(a); M[:3, 3] = [x, y, 0]
            synth.render_tag(img, np.linalg.inv(T_WC) @ M, i, synth.TAG)
        pix = {}
        per.detect(img, synth.K, pix)
        views.append({"K": synth.K, "pix": pix})
    out = survey.corners(views, synth.TAG)
    th = np.arctan2(truth[1][1], truth[1][0])           # W: x along tag 0 -> tag 1
    for i, (x, y, a) in truth.items():
        p = survey._yaw(-th)[:2, :2] @ [x, y]
        got = out["tags"][i]
        assert np.hypot(got[0] - p[0], got[1] - p[1]) < 0.003, (i, got, p)
        assert abs(np.degrees(got[2] - (a - th))) < 0.5
