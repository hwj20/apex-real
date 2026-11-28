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
BARRIER_HALF = (0.02, 0.10, 0.04)     # m: the forearm laid across the path (BLOCK): thin along it, 20 cm across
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


def block_body(robot: RobotPose, action: Action) -> RobotBody:
    """BLOCK: the forearm goes from its rest point straight to the barrier point and stays there, laid across the
    path (its long side perpendicular to the body's motion, action.params['yaw'] = the motion's heading)."""
    p = np.asarray(action.params["point"], float)
    t1 = T_PLAN + action.t_exec
    return RobotBody(f"paddle_{action.arm}", BARRIER_HALF, _linear(robot.rest_W[action.arm], p, T_PLAN, t1),
                     yaw=float(action.params.get("yaw", 0.0)))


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
            yaw = float(np.arctan2(v[1], v[0]))                # the barrier's thin axis along the motion
            p[2] = max(p[2], BARRIER_HALF[2])
            if reachable(robot, arm, p):
                out.append(Action("BLOCK", {"point": p.tolist(), "frac": frac, "yaw": yaw}, t_move(robot, arm, p),
                                  arm))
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
    return out
