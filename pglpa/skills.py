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
BARRIER_TIP = 0.03                     # m: the hand's tip this far past the target point
REACH = 0.36                           # m: shoulder to finger tips, horizontally (UPPER+FORE+HAND 0.356 + the jaw)
ARM_SPEED = 0.25                       # m/s: PLACEHOLDER until M1 measures the arm (servo speed, smoothing)
ARM_START = 0.35                       # s: PLACEHOLDER, command to first motion (bus + server + ramp)
T_PLAN = 0.15                          # s: perception-to-command overhead before the arm starts (measured in M1)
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


def block_body(robot: RobotPose, action: Action) -> RobotBody:
    """BLOCK: the arm goes from its rest point straight to the barrier pose and stays there."""
    c, yaw, _ = barrier_pose(robot, action.arm, action.params["point"])
    t1 = T_PLAN + action.t_exec
    return RobotBody(f"barrier_{action.arm}", BARRIER_HALF, _linear(robot.rest_W[action.arm], c, T_PLAN, t1), yaw=yaw)


def push_body(robot: RobotPose, action: Action) -> RobotBody:
    """PUSH: the hand reaches a point behind the contact point (against the push direction), then pushes."""
    c = np.asarray(action.params["contact"], float)
    u = np.asarray(action.params["direction"], float); u = u / np.linalg.norm(u)
    behind = c - u * (PADDLE_HALF[0] + action.params.get("radius", 0.03) + 0.02)
    t_reach = T_PLAN + action.t_exec
    approach = _linear(robot.rest_W[action.arm], behind, T_PLAN, t_reach)
    push = _linear(behind, behind + u * PUSH_SPEED * PUSH_TIME, t_reach, t_reach + PUSH_TIME)

    def path(t):
        return approach(t) if t <= t_reach else push(t)
    return RobotBody(f"paddle_{action.arm}", PADDLE_HALF, path)


def goals(action: Action, robot: RobotPose) -> list[dict]:
    """The arm pose goals (BODY frame) of an action: [{'x','y','z','pitch','at'}], 'at' = s after the first goal.
    BLOCK: the finger tips BARRIER_TIP past the target point, hand level (pitch 0) and pointing along shoulder ->
    target, so the forearm and hand lie low across the path (barrier_pose). PUSH: the tips behind the contact
    point, then PUSH_SPEED * PUSH_TIME along the push direction."""
    inv = np.linalg.inv(robot.T_W_body)
    body = lambda p: (inv @ np.r_[p, 1.0])[:3]            # noqa: E731
    if action.skill == "BLOCK":
        c, yaw, u = barrier_pose(robot, action.arm, action.params["point"])
        tip = c + u * BARRIER_HALF[0]
        return [{**dict(zip("xyz", body(tip))), "pitch": 0.0, "at": 0.0}]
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


def body_for(robot: RobotPose, action: Action) -> RobotBody:
    return {"BLOCK": block_body, "PUSH": push_body}[action.skill](robot, action)


def candidates(robot: RobotPose, hazard_track: np.ndarray, times: np.ndarray, tau: float, radius: float,
               arms=("left", "right")) -> list[Action]:
    """The coarse grid of Stage I. hazard_track: the endangered body's nominal do-nothing positions (T, 3) over
    `times`. BLOCK: a barrier on the path at 50/70/90 % of the way to the event. PUSH: contact at 30/50 % of the
    way, pushing sideways (either side) or back against its motion. Only reachable points; t_exec from the arm."""
    out = []
    for arm in arms:
        # barriers on the path at 60 / 80 / 95 % of the way to the event, and at the event's own place (where it
        # leaves the table or meets the other body), pulled back by the hand's half width and the body's radius
        k_ev = int(np.searchsorted(times, tau))
        pts = []
        for frac in (0.6, 0.8, 0.95):
            k = int(np.searchsorted(times, frac * tau))
            if k < len(times):
                pts.append((frac, hazard_track[k].copy()))
        if 0 < k_ev < len(times):
            d = hazard_track[k_ev] - hazard_track[max(0, k_ev - 5)]
            d = d / (np.linalg.norm(d) + 1e-9)
            pts.append((1.0, hazard_track[k_ev] - d * (PADDLE_HALF[0] + radius)))
        for frac, p in pts:
            k = min(int(np.searchsorted(times, frac * tau)), len(times) - 2)
            v = hazard_track[k + 1] - hazard_track[max(0, k - 5)]
            yaw = float(np.arctan2(v[1], v[0]))                # the motion's heading (for the record)
            p[2] = max(p[2], BARRIER_HALF[2])
            if reachable(robot, arm, p):
                out.append(Action("BLOCK", {"point": p.tolist(), "frac": frac, "yaw": yaw}, t_move(robot, arm, p),
                                  arm))
                if not feasible(robot, out[-1]):
                    out.pop()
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
