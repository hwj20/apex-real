"""Execution with re-check (paper Alg. 1 last lines; plan §3 exec/): an Action becomes arm pose goals on the real
robot, and every perception tick during the motion asks whether the do-nothing future is still harmful; if not, the
arm stops and goes back (the hazard went away or another agent dealt with it).

Where the robot is in W: the head camera's pose from the corner tags (T_WC) composed with the head's kinematics at
that frame's head angles (xlerobot_api.kin.head_camera_pose: camera in BODY). Arm goals are sent in the BODY frame;
the Pi's server does the IK.

Only run with someone watching (the user's rule: no arm motion unattended).
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import skills
from .timing import now
from .types import Action

sys.path.insert(0, str(Path.home() / "xlr"))

INTERVENE_DEG_S = 0.0      # arm speed for interventions: 0 = the servos' own top speed (the server's default is a
                           # slow 15 deg/s smoothstep for everyday moves)


def T_body_cam(pan: float, tilt: float) -> np.ndarray:
    from xlerobot_api import kin
    o, R = kin.head_camera_pose(pan, tilt)
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = o
    return T


def robot_pose(T_WC: np.ndarray, head: tuple, state: dict) -> skills.RobotPose:
    """RobotPose in W from the camera's pose in W, the head angles of that frame and /state (the hands' present
    positions as their start points)."""
    from xlerobot_api import config
    T_W_body = T_WC @ np.linalg.inv(T_body_cam(*head))
    mount = {s: config.MOUNT[s][:3] for s in ("left", "right")}
    rest = {}
    for s in ("left", "right"):
        pb = state.get("arms", {}).get(s, {}).get("pose_body")
        rest[s] = np.array([pb["x"], pb["y"], pb["z"]]) if pb else np.array([0.22, 0.2 if s == "left" else -0.2, 0.85])
    return skills.RobotPose.from_mount(T_W_body, mount, rest)


class Executor:
    """execute(action, robot, still_harmful) on a thread; log(rec) gets every command and reading (exec.jsonl)."""

    def __init__(self, client, log=None, poll_hz: float = 20.0):
        self.r, self.log, self.dt = client, log or (lambda rec: None), 1.0 / poll_hz
        self.thread, self.result = None, None

    def start(self, action: Action, robot: skills.RobotPose, still_harmful, timeout: float = 4.0) -> None:
        self.thread = threading.Thread(target=self._run, args=(action, robot, still_harmful, timeout), daemon=True)
        self.thread.start()

    def _send(self, side: str, g: dict) -> dict:
        body = {k: float(g[k]) for k in ("x", "y", "z", "pitch")}
        rec = {"t": now(), "cmd": "pose", "side": side, **body}
        try:
            from xlerobot_api import kin                  # the arm's own frame, by this side's calibration (config.MOUNT,
            x, y, z = kin.body_to_arm(side, (body["x"], body["y"], body["z"]))   # 12/3: the Pi's copy is 10.5 cm off)
            out = self.r._call("POST", f"/arm/{side}/pose", {"x": float(x), "y": float(y), "z": float(z),
                                                            "pitch": body["pitch"], "frame": "arm", "wait": False,
                                                            "speed": INTERVENE_DEG_S})
            rec["goal"] = out.get("goal")
        except Exception as e:                            # noqa: BLE001 - unreachable: recorded, the run goes on
            rec["error"] = str(e)
        self.log(rec)
        return rec

    def _run(self, action, robot, still_harmful, timeout):
        side = action.arm
        st0 = self.r.state()
        q0 = {k: v for k, v in st0["groups"][f"{side}_arm"].items() if k != "gripper"}
        G = skills.goals(action, robot)
        dy = action.params.get("base_dy", 0.0)
        t0, k, aborted = now(), 0, None
        sent = self._send(side, G[0]); k = 1
        if "error" in sent:
            self.result = {"ok": False, "why": "unreachable: " + sent["error"]}
            return
        if dy:                                            # S4: the base slides sideways while the arm goes (the
            self.log({"t": now(), "cmd": "base", "dy": dy})    # goal is in the body frame; base_move blocks)
            self.r.base_move(dy=dy)
        while now() - t0 < timeout:
            if k < len(G) and now() - t0 >= G[k]["at"]:
                self._send(side, G[k]); k += 1
            st = self.r.state()
            self.log({"t": now(), "read": st["groups"][f"{side}_arm"], "load": st.get("loads", {}),
                      "fault": st.get("faults")})
            h = still_harmful()
            if h is False:
                aborted = "the do-nothing future no longer harms: stopping and going back"
                break
            time.sleep(self.dt)
        if aborted:
            self.log({"t": now(), "cmd": "abort", "why": aborted})
            # called back in mid-motion: first stand still. A return goal sent to an arm that is still coasting outward
            # is read by the server's watchdog as a joint going the wrong way, and it freezes the arm half-way out
            # (12/3, real: called back 0.3 s after the command). A goal equal to the present position is not watched.
            read = lambda: {k: v for k, v in self.r.state()["groups"][f"{side}_arm"].items() if k != "gripper"}  # noqa: E731
            prev = read()
            self.r._call("POST", f"/arm/{side}/joints", {"joints": prev, "wait": False})
            t1 = now()
            while now() - t1 < 1.5:
                time.sleep(0.1)
                cur = read()
                if max(abs(cur[k] - prev[k]) for k in cur) < 0.4:
                    break
                prev = cur
            self.log({"t": now(), "cmd": "stood still"})
        self.r._call("POST", f"/arm/{side}/joints", {"joints": q0, "wait": True, "speed": 30.0})
        self.log({"t": now(), "cmd": "return", "joints": q0})
        if dy:                                            # and back to where the trial started
            self.r.base_move(dy=-dy)
            self.log({"t": now(), "cmd": "base", "dy": -dy})
        self.result = {"ok": aborted is None, "aborted": aborted, "seconds": now() - t0}
