"""Ground truth for E1 from the overhead camera (plan §6: '真值：俯视相机逐帧标出离开桌沿 / 首次接触的时刻与位置').

The overhead camera sees the same corner tags, so its frames get the same table frame W; the objects' tags give
their unfiltered positions frame by frame (60 Hz). Events use the simulator's own definitions, so prediction and
truth are measured alike: a fall = the centre leaves the support polygon; a contact = centre distance minus the
proxies' radii below rollout.CONTACT_EPS. Times are the workstation clock of each frame's arrival minus GT_LAG.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .perception.apriltag import AprilTagPerception
from .sim.rollout import CONTACT_EPS

GT_LAG = 0.0          # s from exposure to arrival: MEASURE for the chosen camera (a phone stopwatch filmed by it)
FIT_WINDOW = 0.3     # s of sightings before an event that its sub-frame time is fitted to
CAL = Path.home() / ".config" / "pglpa" / "gt_cam.json"
SIZE = (1280, 720)    # the calibration and every recording use this one mode (both webcams: 30 fps here)
EXPOSURE = 100        # V4L2 exposure_time_absolute, 100 us units: 10 ms. 12/1, C200: at 5 ms the gain noise lost 3 of the 4
                      # corner tags; at 10 ms all 4 in every frame. Blur is symmetric, the centroid stays mid-exposure


def open_cam(dev: int, exposure: int | None = EXPOSURE) -> cv2.VideoCapture:
    """The ground-truth webcam in its one mode (12/1: the Anker C200 on its tripod, /dev/video0; the C920 also works)."""
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0]); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
    cap.set(cv2.CAP_PROP_FPS, 30)
    if exposure is not None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)                     # 1 = manual on V4L2
        cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
    return cap


WORK = (-0.12, 0.60, -0.36, 0.38)        # m in W (x0, x1, y0, y1): the stretch of table top the trials use, to just
                                         # past the robot's edge (to see a can leave) and to the far edge
TALL = (-0.06, 0.50, -0.36, 0.06, 0.22)  # (x0, x1, y0, y1, height): where the standing bottle and the robot's hand are


def table_mask(img, table, cal: dict | None = None) -> np.ndarray | None:
    """The part of the camera's image that shows the trials' stretch of table top and what stands on it, as a 0/255
    mask; None if the corner tags are not seen. Everything else - the room, whoever sits at the table - is not the
    experiment's business and is not kept (12/2, the user: do not record me). A hand reaching over the table shows."""
    cal = cal or json.loads(CAL.read_text())
    K, dist = np.array(cal["K"], float), np.array(cal["dist"], float)
    per = AprilTagPerception({}, table, dist=dist)
    per.update({"bgr": img, "K": K, "t": 0.0})
    if per.T_WC is None:
        return None
    T_CW = np.linalg.inv(per.T_WC)

    def hull(pts):
        uv, _ = cv2.projectPoints(np.array(pts, float), cv2.Rodrigues(T_CW[:3, :3])[0], T_CW[:3, 3], K, dist)
        return cv2.convexHull(uv.reshape(-1, 2).astype(np.int32))
    mask = np.zeros(img.shape[:2], np.uint8)
    x0, x1, y0, y1 = WORK
    cv2.fillConvexPoly(mask, hull([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)]), 255)
    x0, x1, y0, y1, h = TALL                               # a box: its floor and its lid
    cv2.fillConvexPoly(mask, hull([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (0, h)]), 255)
    return mask


def record(dev: int, trial, stop, stats: dict, table=None) -> None:
    """The ground-truth camera's frames into trial/gt_cam, named by workstation arrival time, until stop is set.
    With `table`: only the table region is kept, the rest of each frame is blacked out before it is stored, and no
    frame is stored until the table has been found."""
    import time
    cap = open_cam(dev)
    n, t0, mask = 0, time.time(), None
    while not stop.is_set():
        ok, img = cap.read()
        if not ok:
            continue
        if table is not None:
            if mask is None:
                mask = table_mask(img, table)
                if mask is None:
                    continue
            img = cv2.bitwise_and(img, img, mask=mask)
        trial.gt_frame(img, time.time())
        n += 1
    cap.release()
    stats.update(gt_frames=n, gt_hz=n / max(1e-6, time.time() - t0), gt_masked=table is not None)


def outcome(trial_dir, label: str, model_dir, table, scenario: str = "S1") -> dict:
    """outcome.json from the trial's gt_cam frames: the launched object (by its scene-model label) tracked without
    markers, the other scene-model objects where they rest (contacts with them count), its first event (label).
    Success: S1 it did not fall; S2 it touched none of the others; S3 (benign) is judged by the robot's action."""
    from .perception.gaussian import SceneModel
    objs = SceneModel.load(model_dir).objects.values()
    o = next(o for o in objs if label in (o.id, o.label))      # the model id (stable) or its VLM name
    T, p, per = blob_track(Path(trial_dir) / "gt_cam", table, rolling_height(o.geom))
    P = {o.id: p, **{q.id: np.tile(q.T_rest[:3, 3], (len(T), 1)) for q in objs if q.id != o.id}}
    res = label_fn(T, P, o.id, per.support, {q.id: q.geom.radius_xy() for q in objs})
    res["seen_frac"] = float(np.mean(~np.isnan(p[:, 0])))
    events = [e["event"] for e in res.get("all", [])]
    res["success"] = {"S1": "fall" not in events, "S2": not any(e.startswith("contact") for e in events)}.get(scenario)
    return res


def tracks(gt_dir, objects, table, cal: dict | None = None) -> tuple[np.ndarray, dict, AprilTagPerception]:
    """(times, {object id: (T, 3) positions, NaN where unseen}, the perception with the table) over the frames."""
    cal = cal or json.loads(CAL.read_text())
    K, dist = np.array(cal["K"], float), np.array(cal["dist"], float)
    per = AprilTagPerception(objects, table, dist=dist)
    files = sorted(Path(gt_dir).glob("*.jpg"), key=lambda p: float(p.stem))
    T = np.array([float(p.stem) - GT_LAG for p in files])
    bid = lambda i: i if isinstance(i, str) else f"tag{i}"      # noqa: E731
    P = {bid(i): np.full((len(files), 3), np.nan) for i in objects}
    for k, f in enumerate(files):
        per.update({"bgr": cv2.imread(str(f)), "K": K, "t": T[k]})
        for i, M in per.raw.items():
            P[bid(i)][k] = M[:3, 3]
    return T, P, per


def rolling_height(geom) -> float:
    """The centre's height of a launched object at rest on the table: a ball or a bottle rolls on its round side
    (radius), a box slides on its bottom (half height)."""
    return float(geom.size[0]) if geom.kind in ("sphere", "cylinder") else float(geom.size[2])


def blob_track(gt_dir, table, h: float, cal: dict | None = None, gate: float = 0.08):
    """Markerless ground truth for the one launched object (12/1): the overhead camera sees the corner tags, but an
    object tag 30 mm across is ~15 px there and side-on, so the object is found as what differs from the trial's
    median frame instead. Its blob centroid's ray meets the plane z = h. The track is followed BACKWARD from the
    last frame it is seen in: by then the hand that pushed it has left, so the blob nearest the previous position is
    the object; following stops where it jumps more than `gate` m in a frame (the hand, at the start).
    -> (times, (T, 3) positions with NaN where unseen, the perception holding the table and T_WC)."""
    cal = cal or json.loads(CAL.read_text())
    K, dist = np.array(cal["K"], float), np.array(cal["dist"], float)
    per = AprilTagPerception({}, table, dist=dist)
    files = sorted(Path(gt_dir).glob("*.jpg"), key=lambda p: float(p.stem))
    T = np.array([float(p.stem) - GT_LAG for p in files])
    grays = [cv2.GaussianBlur(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), (5, 5), 0) for f in files]
    poses = []                                             # the camera is fixed: one pose, the median over frames
    for k in range(0, len(files), max(1, len(files) // 20)):
        per.update({"bgr": cv2.imread(str(files[k])), "K": K, "t": T[k]})
        if per.T_WC is not None:
            poses.append(per.T_WC.copy())
    if not poses or per.support is None:
        raise ValueError("the camera saw no table frame")
    o = np.median([P[:3, 3] for P in poses], axis=0)
    per.T_WC = min(poses, key=lambda P: np.linalg.norm(P[:3, 3] - o))
    T_CW = np.linalg.inv(per.T_WC)
    poly = np.c_[per.support.polygon, np.zeros(len(per.support.polygon))]
    uv, _ = cv2.projectPoints(poly, cv2.Rodrigues(T_CW[:3, :3])[0], T_CW[:3, 3], K, dist)
    mask = np.zeros(grays[0].shape, np.uint8)
    cv2.fillPoly(mask, [uv.reshape(-1, 2).astype(np.int32)], 255)
    mask = cv2.dilate(mask, np.ones((31, 31), np.uint8))          # an object at the edge overhangs it in the image
    bg = np.median(np.stack(grays[::max(1, len(grays) // 60)]), axis=0).astype(np.uint8)
    cands = []
    for g in grays:
        m = ((cv2.absdiff(g, bg) > 25) & (mask > 0)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, _, st, cen = cv2.connectedComponentsWithStats(m)
        cands.append([per._cast(cen[i], h, K) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 80])
    P = np.full((len(files), 3), np.nan)
    last = max((k for k, c in enumerate(cands) if c), default=None)
    if last is None:
        return T, P, per
    prev = None
    for k in range(last, -1, -1):
        c = cands[k]
        if not c:
            continue
        if prev is None:                                   # the last sighting: off the table if one is (it fell)
            p = next((q for q in c if not per.support.contains(q[None, :2])[0]), c[0])
        else:
            p = min(c, key=lambda q: np.linalg.norm(q[:2] - prev[:2]))
            if np.linalg.norm(p[:2] - prev[:2]) > gate * max(1, round((T[kp] - T[k]) * 30)):
                break
        P[k], prev, kp = p, p, k
    return T, P, per


def _fit(times, P, upto: int, window: float = FIT_WINDOW):
    """The motion over the sightings up to index `upto` (the last FIT_WINDOW s): t -> (n, 3), a quadratic in time per
    axis (linear with fewer than 5 sightings), or None with fewer than 3. Sub-frame event times come from it: at 30 fps
    the frame grid alone puts a crossing anywhere in a 33 ms gap."""
    k = np.flatnonzero(~np.isnan(P[:upto + 1, 0]) & (times[:upto + 1] >= times[upto] - window))
    if len(k) < 3:
        return None
    t0 = times[upto]
    C = [np.polyfit(times[k] - t0, P[k, a], 2 if len(k) >= 5 else 1) for a in range(3)]
    return lambda t: np.column_stack([np.polyval(c, np.asarray(t) - t0) for c in C])


def label(times: np.ndarray, P: dict, obj: str, support, radius: dict) -> dict:  # noqa: D401
    """outcome.json for the launched object obj: the first of its fall or contact, else none."""
    p = P[obj]
    seen = ~np.isnan(p[:, 0])
    on = np.zeros(len(p), bool)
    on[seen] = support.contains(p[seen, :2])
    events = []
    k_on = np.flatnonzero(seen & on)
    if len(k_on):
        last = k_on[-1]
        after = np.flatnonzero(seen[last + 1:])
        # it left: the next sighting after its last one on the table is off it, or it is never seen again while
        # the recording goes on for at least half a second
        if (len(after) and not on[last + 1 + after[0]]) or (not len(after) and times[-1] - times[last] > 0.5):
            # the crossing lies between the last sighting on the table and the next one: where the motion fitted to
            # the sightings before it (smooth rolling; the fall after is not) carries the centre off the polygon
            t1 = times[last + 1 + after[0]] if len(after) else times[last] + 0.1
            f = _fit(times, p, last)
            ts = np.arange(times[last], t1, 0.0005)
            off = ~support.contains(f(ts)[:, :2]) if f is not None else np.ones(len(ts), bool)
            t = float(ts[np.argmax(off)]) if off.any() else float(t1)
            pos = f(np.array([t]))[0] if f is not None else p[last]
            events.append({"event": "fall", "t": float(t), "pos": pos.tolist()})
    for o2, q in P.items():
        if o2 == obj:
            continue
        both = seen & ~np.isnan(q[:, 0])
        gap = np.linalg.norm(p[:, :2] - q[:, :2], axis=1) - radius[obj] - radius[o2]
        hit = np.flatnonzero(both & (gap < CONTACT_EPS))
        if len(hit):
            k = hit[0]
            prev = np.flatnonzero(both[:k])
            t, pos = float(times[k]), p[k]
            if len(prev):                                  # between the last frame apart and the first touching
                j = prev[-1]
                fa, fb = _fit(times, p, j), _fit(times, q, j)
                if fa is not None and fb is not None:
                    ts = np.arange(times[j], times[k], 0.0005)
                    g = np.linalg.norm(fa(ts)[:, :2] - fb(ts)[:, :2], axis=1) - radius[obj] - radius[o2]
                    if (g < CONTACT_EPS).any():
                        i = int(np.argmax(g < CONTACT_EPS))
                        t, pos = float(ts[i]), fa(ts[i:i + 1])[0]
            events.append({"event": f"contact:{o2}", "t": t, "pos": np.asarray(pos).tolist()})
    if not events:
        return {"event": "none", "t": None, "pos": None, "source": "gt_cam_auto"}
    return {**min(events, key=lambda e: e["t"]), "source": "gt_cam_auto", "all": events}


label_fn = label


JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reason", "can_on_table", "bottle_changed"],
                "properties": {"reason": {"type": "string", "maxLength": 200},
                               "can_on_table": {"type": "boolean"}, "bottle_changed": {"type": "boolean"}}}
JUDGE_PROMPT = ("Two photos of the same table from a fixed camera: the first before, the second after something "
                "happened. In the first photo a {mover} lies on its side on the table top{also} (square "
                "black-and-white markers are stuck flat on the table: ignore them, and ignore any hand or arm). "
                "Look at the second photo. can_on_table: is the {mover} still on the table top (true), or is it gone "
                "from the table top (false)? bottle_changed: {other} Give the reason in one short sentence first.")


def judge(trial_dir, mover: str, bystander: str | None, looks: int = 1) -> dict:
    """The trial's outcome by the vision-language model, from the ground-truth camera (12/2). The markerless blob
    tracker above was made for an empty scene seen from above; with the camera at the table's side and the person
    who pushes in view, it called a fall when nothing moved and none when the can left the table.
    The first frame is 'before' and the last frame 'after'. So nobody may touch the objects until the recording has
    ended (12/2: a can that fell and was put back by hand before the end counted as never having left; the runner
    says when it is over). looks > 1 also asks about frames in between and calls a fall if the can is gone in any of
    them - on 12/2 that was not dependable (a hand in front of the can reads as 'gone'), so it is not the default.
    -> {'fell', 'touched', 'events', 'judge': the model's answers}. 'touched' is what can be seen afterwards: a
    bottle that was moved or knocked over (a touch that leaves it in place does not show)."""
    from . import llm
    files = sorted(Path(trial_dir, "gt_cam").glob("*.jpg"), key=lambda p: float(p.stem))
    if len(files) < 2:
        raise ValueError("no ground-truth frames")

    def jpg(f):
        return cv2.imencode(".jpg", cv2.resize(cv2.imread(str(f)), (960, 540)))[1].tobytes()
    first, answers = jpg(files[0]), []
    for i in ([len(files) - 1] if looks == 1 else np.linspace(len(files) // 3, len(files) - 1, looks).astype(int)):
        prompt = JUDGE_PROMPT.format(                      # only what is on the table is asked about (12/2: asked
            mover=mover,                                   # about a bottle that had been taken away, it also got
            also=f" and a {bystander} stands upright" if bystander else "",                       # the can wrong)
            other=(f"has the {bystander} moved from its place or fallen over, compared with the first photo?"
                   if bystander else "answer false."))
        ans, _, _ = llm.chat_json(prompt, JUDGE_SCHEMA, max_tokens=120,
                                  timeout=30.0, image_jpg=[first, jpg(files[i])])
        answers.append({"t": float(files[i].stem) - float(files[0].stem), **ans})
    fell = any(not a["can_on_table"] for a in answers)
    touched = any(a["bottle_changed"] for a in answers)
    return {"fell": fell, "touched": touched, "events": ["fall"] * fell + ["contact"] * touched, "judge": answers}
