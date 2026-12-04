"""The skill library (paper Table I; plan §3 skills/): each skill gives a nominal motion in W, its parameter grid, an
execution-time estimate and a reachability test. Only BLOCK and PUSH so far (plan: the two least sensitive to servo
precision); CATCH / RELOCATE / REPOSITION come with grasping.

The robot's hand is modelled as a paddle (a box the size of the closed SO-101 gripper) moved kinematically.
Where the robot is: T_W_body (its base frame in W), from the head camera's pose in W (the corner tags) and the head's
kinematics; the arms' shoulders are config.MOUNT in that frame.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .sim.rollout import RobotBody
from .types import Action

PADDLE_HALF = (0.035, 0.035, 0.04)    # m: the closed gripper, roughly (PUSH)
# BLOCK's barrier is the arm's distal part (forearm + hand, ~20 cm) lowered to the table along the line from its
# shoulder to the target: an SO-101 arm cannot lay its forearm in any other direction there (11/27: it was a box
# turned across the motion, which the real arm cannot form). Long axis = local x, along shoulder -> target.
BARRIER_HALF = (0.10, 0.025, 0.03)
# the hand's centre this high above the table when blocking: its underside clears the table by ~1.5 cm (12/1: at 3 cm
# the hand came down onto the table) and it still spans a lying can's centre (3 cm up) and a ball's
BLOCK_Z = BARRIER_HALF[2] + 0.015
# The hand's pitch in a BLOCK (deg; 0 = level, as simulated). On the robot the backend sets it negative: with a level
# hand the wrist and forearm come down onto the basket in front of the chassis before the fingers reach the table
# (12/3, the user watching); tilted, the finger tips are the lowest point and the wrist stays above the table edge.
BLOCK_PITCH = 0.0
BARRIER_TIP = 0.03                     # m: the hand's tip this far past the target point
REACH = 0.36                           # m: shoulder to finger tips, horizontally (UPPER+FORE+HAND 0.356 + the jaw)
ARM_SPEED = 0.227                      # m/s, M1 12/1 (m1_block): rest -> a block point 0.26 m away settled in 1.25 s
ARM_START = 0.107                      # s, M1 12/1: command to first motion (bus + server)
T_PLAN = 0.15                          # s: perception-to-command overhead before the arm starts (measured in M1)
# A rollout's clock starts at the belief's stamp (the frame's exposure), but the command leaves only after the frame's
# age at the planner and the decision itself: the arm starts T_LAG + T_PLAN after the stamp, not T_PLAN (12/1 sim:
# barriers planned 0.55 s too early landed behind the can). Measured in M1: frame age 0.25 s, Stage I <= 0.45 s.
FRAME_AGE = 0.18                       # s, measured on the robot 12/2 (frame 0.14 + perception 0.04)
STAGE1_S = 0.45
LLM_S = 0.4                            # s: the language model's answer (12/2: 0.3 s on the robot after a warm-up, 0.3-0.6 in the runs)
T_LAG = FRAME_AGE + STAGE1_S
PUSH_SPEED = 0.3                       # m/s along the push direction
PUSH_TIME = 0.35                       # s of pushing


@dataclass
class RobotPose:
    """The base in W and its arms' shoulder points in W."""
    T_W_body: np.ndarray
    shoulders_W: dict                   # 'left' / 'right' -> (3,)
    rest_W: dict                        # where each hand starts (its folded/ready pose), (3,)

    @classmethod
    def from_mount(cls, T_W_body: np.ndarray, mount: dict, rest_body: dict) -> "RobotPose":
        sh = {s: (T_W_body @ np.r_[m[0], m[1], m[2], 1.0])[:3] for s, m in mount.items()}
        rest = {s: (T_W_body @ np.r_[p, 1.0])[:3] for s, p in rest_body.items()}
        return cls(T_W_body, sh, rest)


def reachable(robot: RobotPose, arm: str, p) -> bool:
    sh = robot.shoulders_W[arm]
    return float(np.hypot(p[0] - sh[0], p[1] - sh[1])) <= REACH and -0.05 <= p[2] - 0.0 <= 0.4


def t_move(robot: RobotPose, arm: str, p) -> float:
    return ARM_START + float(np.linalg.norm(np.asarray(p) - robot.rest_W[arm])) / ARM_SPEED


# S4 (12/1): a point out of the arm's reach is reached by sliding the base sideways along its own y axis (the table
# edge it faces) while the arm goes to its pose (the same joint goal wherever the base is): the slower of the two
# sets the time. (One after the other took 3.4 s for a 0.15 m step and lost S4 cans that fall in 4-6 s.) The base is slow: 0.12 m took 1.7 s, 0.30 m 3.5 s (11/29-12/1 logs).
# 12/2: every 5 cm up to 30 (was 15 and 30 only: a point 2 cm beyond a 15 cm step's reach cost a 30 cm one, 3.5 s
# instead of 2.5, and with it the can)
BASE_SHIFTS = tuple(s * k * 0.05 for k in range(1, 7) for s in (1, -1))     # m, + = the robot's left
BASE_SPEED, BASE_START = 0.10, 0.5                     # m/s, s (ramp and command overhead)


def shifted(robot: RobotPose, dy: float) -> RobotPose:
    """The robot after a sideways base move of dy (m, + left): every point of it moves by dy along its body y."""
    if not dy:
        return robot
    off = robot.T_W_body[:3, 1] * dy
    T = robot.T_W_body.copy(); T[:3, 3] += off
    return RobotPose(T, {s: p + off for s, p in robot.shoulders_W.items()}, {s: p + off for s, p in robot.rest_W.items()})


def t_base(dy: float) -> float:
    return BASE_START + abs(dy) / BASE_SPEED if dy else 0.0


def exec_time(robot: RobotPose, arm: str, p, base_dy: float = 0.0) -> float:
    """Command to the hand in place: the base move first (if any), then the arm from its (moved) rest point."""
    return max(t_base(base_dy), t_move(shifted(robot, base_dy), arm, p))


def _linear(a, b, t0, t1):
    a, b = np.asarray(a, float), np.asarray(b, float)

    def path(t):
        u = 0.0 if t <= t0 else (1.0 if t >= t1 else (t - t0) / (t1 - t0))
        return a + (b - a) * u
    return path


def barrier_pose(robot: RobotPose, arm: str, p) -> tuple[np.ndarray, float, np.ndarray]:
    """(centre, yaw, u) of the BLOCK barrier for target point p: u = the unit shoulder -> p direction in the table
    plane; the barrier lies along u with its tip BARRIER_TIP past p."""
    p = np.asarray(p, float)
    d = p[:2] - robot.shoulders_W[arm][:2]
    u = np.r_[d / (np.linalg.norm(d) + 1e-9), 0.0]
    return p + u * (BARRIER_TIP - BARRIER_HALF[0]), float(np.arctan2(u[1], u[0])), u


def block_body(robot: RobotPose, action: Action, lag: float = 0.0) -> RobotBody:
    """BLOCK: the arm goes from its rest point straight to the barrier pose and stays there (during the base's
    sideways move, if the action has one)."""
    dy = action.params.get("base_dy", 0.0)
    rob = shifted(robot, dy)
    c, yaw, _ = barrier_pose(rob, action.arm, action.params["point"])
    t0, t1 = lag + T_PLAN, lag + T_PLAN + action.t_exec
    return RobotBody(f"barrier_{action.arm}{'_base' if dy else ''}", BARRIER_HALF,
                     _linear(robot.rest_W[action.arm], c, t0, t1), yaw=yaw)


def push_body(robot: RobotPose, action: Action, lag: float = 0.0) -> RobotBody:
    """PUSH: the hand reaches a point behind the contact point (against the push direction), then pushes."""
    c = np.asarray(action.params["contact"], float)
    u = np.asarray(action.params["direction"], float); u = u / np.linalg.norm(u)
    behind = c - u * (PADDLE_HALF[0] + action.params.get("radius", 0.03) + 0.02)
    t_reach = lag + T_PLAN + action.t_exec
    approach = _linear(robot.rest_W[action.arm], behind, lag + T_PLAN, t_reach)
    push = _linear(behind, behind + u * PUSH_SPEED * PUSH_TIME, t_reach, t_reach + PUSH_TIME)

    def path(t):
        return approach(t) if t <= t_reach else push(t)
    return RobotBody(f"paddle_{action.arm}", PADDLE_HALF, path)


def goals(action: Action, robot: RobotPose) -> list[dict]:
    """The arm pose goals (BODY frame) of an action: [{'x','y','z','pitch','at'}], 'at' = s after the first goal.
    BLOCK: the finger tips BARRIER_TIP past the target point, hand level (pitch 0) and pointing along shoulder ->
    target, so the forearm and hand lie low across the path (barrier_pose). PUSH: the tips behind the contact
    point, then PUSH_SPEED * PUSH_TIME along the push direction."""
    robot = shifted(robot, action.params.get("base_dy", 0.0))   # the arm acts from where the base will be
    inv = np.linalg.inv(robot.T_W_body)
    body = lambda p: (inv @ np.r_[p, 1.0])[:3]            # noqa: E731
    if action.skill == "BLOCK":
        c, yaw, u = barrier_pose(robot, action.arm, action.params["point"])
        tip = c + u * BARRIER_HALF[0]
        return [{**dict(zip("xyz", body(tip))), "pitch": BLOCK_PITCH, "at": 0.0}]
    if action.skill == "PUSH":
        c = np.asarray(action.params["contact"], float)
        u = np.asarray(action.params["direction"], float); u = u / np.linalg.norm(u)
        behind = c - u * (PADDLE_HALF[0] + action.params.get("radius", 0.03) + 0.02)
        end = behind + u * PUSH_SPEED * PUSH_TIME
        return [{**dict(zip("xyz", body(behind))), "pitch": 0.0, "at": 0.0},
                {**dict(zip("xyz", body(end))), "pitch": 0.0, "at": action.t_exec}]
    raise ValueError(f"no execution for {action.skill}")


def feasible(robot: RobotPose, action: Action) -> bool:
    """Every goal of the action has an IK solution inside the joint limits (the Pi's own kinematics, xlerobot_api.kin)
    - the real reach, not a radius (11/27: r = 0.355 m passed the 0.36 m radius but has no level-hand solution)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path.home() / "xlr"))
    from xlerobot_api import kin
    K = kin.ArmKinematics(action.arm)
    return all(K.arm_ik(*kin.body_to_arm(action.arm, (g["x"], g["y"], g["z"])), g["pitch"]) is not None
               for g in goals(action, robot))


def body_for(robot: RobotPose, action: Action, lag: float = 0.0) -> RobotBody:
    """lag: s from the clock's zero to the command (T_LAG in a rollout from a belief; 0 once commanded)."""
    return {"BLOCK": block_body, "PUSH": push_body}[action.skill](robot, action, lag)


_TARGETS: dict = {}


def block_targets(robot: RobotPose, arm: str) -> np.ndarray:
    """Every point (M, 3) in W where this arm can lay its forearm on the table from where the robot stands: a grid
    around the shoulder, kept where the arm's own kinematics has a solution (feasible). Worked out once per pose."""
    key = (arm, tuple(np.round(robot.T_W_body, 3).ravel()))
    if key not in _TARGETS:
        sh, fwd = robot.shoulders_W[arm], np.arctan2(robot.T_W_body[1, 0], robot.T_W_body[0, 0])
        pts = [np.array([sh[0] + r * np.cos(fwd + az), sh[1] + r * np.sin(fwd + az), BLOCK_Z])
               for r in np.arange(0.16, REACH + 1e-6, 0.02) for az in np.radians(np.arange(-100, 101, 6))]
        ok = [q for q in pts if feasible(robot, Action("BLOCK", {"point": q.tolist()}, 0.0, arm))]
        _TARGETS[key] = np.array(ok).reshape(-1, 3)
    return _TARGETS[key]


def _blocks(robot: RobotPose, arm: str, P: np.ndarray, T: np.ndarray, half_width: float) -> list[tuple]:
    """The arm's block targets whose bar lies across the path P (K, 2; times T): for each station of the path (4 cm
    steps) the target crossing it most squarely -> [(time the body gets there, target point)], along the path.
    A bar counts as across the path when the path's centre line passes within 0.6 of the body's half width of it:
    the body cannot get by without meeting it; whether meeting it there stops the body is the rollouts' call."""
    tg = block_targets(robot, arm)
    if not len(tg) or len(P) < 2:
        return []
    u = tg[:, :2] - robot.shoulders_W[arm][:2]
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9
    a = tg[:, :2] - u * (2 * BARRIER_HALF[0] - BARRIER_TIP)            # the bar's near end; its tip is a + ab
    ab = u * 2 * BARRIER_HALF[0]
    rel = P[None, :, :] - a[:, None, :]                                # (M, K, 2)
    s = np.clip((rel @ u[:, :, None])[..., 0] / (2 * BARRIER_HALF[0]), 0.0, 1.0)     # where along the bar
    d = np.linalg.norm(rel - s[..., None] * ab[:, None, :], axis=2)    # path point to bar
    k = d.argmin(axis=1)
    m = np.arange(len(tg))
    ok = (d[m, k] < 0.6 * half_width) & (k > 0)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    best = {}
    for i in np.where(ok)[0]:
        b = int(arc[k[i]] / 0.04)
        off = abs(s[i, k[i]] - 0.5) + d[i, k[i]]                       # squarely: mid-bar on the centre line
        if b not in best or off < best[b][0]:
            best[b] = (off, float(T[k[i]]), tg[i])
    return [(t, q) for _, (_, t, q) in sorted(best.items())]


def candidates(robot: RobotPose, hazard_track: np.ndarray, times: np.ndarray, tau: float, radius: float,
               arms=("left", "right"), base: bool = True, half_width: float | None = None,
               lead: float = 0.0, late: float | None = None) -> list[Action]:
    """The coarse grid of Stage I. hazard_track: the endangered body's nominal do-nothing positions (T, 3) over
    `times`, tau: when the event happens on it.
    BLOCK: from everything the arm can do (block_targets), the bars that lie across the path before the event;
    per arm up to three - the first the hand can be at in time, the last before the event, and one between.
    half_width: the body's half extent across its motion. lead: s from the track's clock zero to the arm's start
    (the belief's age, the decision, the command), late: when the event happens in the slowest future that has it -
    only a bar the hand cannot reach even then is dropped here. Where no bar of an arm is in time from where the
    robot stands, the nearest sideways base move that gives one.
    (Until 12/2 night: four points on the path's centre line, at 60/80/95/100 % of the way. Most fell outside what
    the arm can do - a level forearm needs the point within 32 cm of the shoulder - and 'no reachable action' was
    read for seconds while the can rolled through places the arm could have barred; a can whose centre line ran
    3 cm beyond reach was never barred, though the bar's tip covers it.)
    PUSH: contact at 30/50 % of the way, pushing sideways (either side) or back against its motion."""
    out = []
    half_width = radius if half_width is None else half_width
    late = tau if late is None else late
    k_ev = int(np.searchsorted(times, tau))
    step = max(1, int(round(0.04 / max(times[1] - times[0], 1e-6))))
    P, T = hazard_track[:max(k_ev, 2):step, :2], times[:max(k_ev, 2):step]
    for arm in arms:
        def in_time(rob, dy):
            got = []
            for t, q in _blocks(rob, arm, P, T, half_width):
                te = exec_time(robot, arm, q, dy)
                if t * late / max(tau, 1e-6) - (lead + T_PLAN + te) > 0:
                    got.append((t, q, te))
            return got
        got, dy = in_time(robot, 0.0), 0.0
        if not got and base:
            for dy in sorted(BASE_SHIFTS, key=abs):
                got = in_time(shifted(robot, dy), dy)
                if got:
                    break
        pick = [got[i] for i in sorted({0, len(got) // 2, len(got) - 1})] if got else []
        for t, q, te in pick:
            k = min(int(np.searchsorted(times, t)), len(times) - 2)
            v = hazard_track[k + 1] - hazard_track[max(0, k - 5)]
            par = {"point": q.tolist(), "frac": t / max(tau, 1e-6), "yaw": float(np.arctan2(v[1], v[0]))}
            if dy:
                par["base_dy"] = dy
            out.append(Action("BLOCK", par, te, arm))
        for frac in (0.3, 0.5):
            k = int(np.searchsorted(times, frac * tau))
            if k + 1 >= len(times):
                continue
            c = hazard_track[k]
            v = hazard_track[k + 1] - hazard_track[k]
            v = v[:2] / (np.linalg.norm(v[:2]) + 1e-9)
            for name, d in (("left", np.array([-v[1], v[0]])), ("right", np.array([v[1], -v[0]])), ("back", -v)):
                if reachable(robot, arm, c):
                    out.append(Action("PUSH", {"contact": c.tolist(), "direction": [d[0], d[1], 0.0], "side": name,
                                               "frac": frac, "radius": radius}, t_move(robot, arm, c), arm))
                    if not feasible(robot, out[-1]):
                        out.pop()
    return out
