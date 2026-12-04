"""The robot as it looks, for images of the simulated scene (12/3).

The physics of a trial (backends.sim.World) knows the robot only as the kinematic bar a skill moves: that is what was
validated against the robot's timing, and it stays as it is. For pictures - the paper's figures, and the images a
vision model is shown - this module puts the robot's own model next to it: the XLeRobot MuJoCo model (the upstream
project's simulation/mujoco/xlerobot.xml: base, two SO-101 arms), standing where the trial's robot stands, with the
scene's objects copied from the physics world frame by frame. Nothing here is stepped; poses are set and drawn.

    view = RobotView(world, robot)            # once per trial
    view.sync(world, action, t_since_command) # objects from the physics; the acting arm along its motion
    frame = head_view(view, cam)              # the same camera as everywhere else (backends.sim.head_view)
"""
from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np

from .. import skills

MJCF = Path(os.environ.get("PGLPA_ROBOT_MJCF", Path.home() / "Documents/personal/XLeRobot/simulation/mujoco/xlerobot.xml"))
# The model's own frame: it faces +y, its arms sit at x = +-0.15, their shoulder-lift axes at (y, z) = LIFT_YZ.
LIFT_YZ = (0.166, 0.924)
# Which of the model's arms is the robot's right / left one (facing +y, the arm at +x is on the right; the model's
# joint names say L for it), and the four joints that place the hand.
ARM = {"right": ("_L", "Fixed_Jaw", "Wrist_Pitch_Roll"), "left": ("_R", "Fixed_Jaw_2", "Wrist_Pitch_Roll_2")}
JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch")
FOLDED = np.array([0.0, 3.3, 3.0, 0.3])               # an arm tucked in, as the robot rests


def _quat_z(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


class RobotView:
    def __init__(self, world, robot: skills.RobotPose, mjcf: Path = MJCF):
        xml = Path(mjcf).read_text().replace('meshdir="./assets/"', f'meshdir="{Path(mjcf).parent / "assets"}/"')
        # where the model stands: its two lift axes on the robot's two shoulders (their midpoint and direction)
        L, R = robot.shoulders_W["left"], robot.shoulders_W["right"]
        yaw = float(np.arctan2(R[1] - L[1], R[0] - L[0]))
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
        t = (L + R) / 2 - Rz @ np.array([0.0, LIFT_YZ[0], LIFT_YZ[1]])
        old = '<body name="chassis" pos="0 0 0.035" quat="0.707108 0 0 0.707108">'
        if old not in xml:
            raise ValueError("the robot model's chassis line is not the one this module places")
        q = np.zeros(4); mujoco.mju_mulQuat(q, _quat_z(yaw), np.array([0.707108, 0, 0, 0.707108]))
        p = Rz @ np.array([0, 0, 0.035]) + t
        xml = xml.replace(old, f'<body name="chassis" pos="{p[0]} {p[1]} {p[2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}">')
        xml = xml.replace('rgba="0.2 0.2 0.6 0.2"', 'rgba="0.55 0.57 0.6 1"')          # the cart: a plain grey body
        # the scene, copied from the physics world: table, floor and every object as a body whose pose is set
        wm, parts = world.m, []
        gname = lambda i: mujoco.mj_id2name(wm, mujoco.mjtObj.mjOBJ_GEOM, i)
        kinds = {mujoco.mjtGeom.mjGEOM_PLANE: "plane", mujoco.mjtGeom.mjGEOM_BOX: "box",
                 mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder", mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
                 mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule"}
        self.objects = []
        for i in range(wm.ngeom):
            n = gname(i) or ""
            kind = kinds[int(wm.geom_type[i])]
            size, rgba = " ".join(map(str, wm.geom_size[i])), " ".join(map(str, wm.geom_rgba[i]))
            if n in ("table", "floor"):
                pos = " ".join(map(str, wm.geom_pos[i]))
                parts.append(f'<geom name="v_{n}" type="plane" pos="{pos}" size="{size}" rgba="{rgba}" contype="0" conaffinity="0"/>')
            elif n.startswith("g_") and n[2:] in world.ids:
                parts.append(f'<body name="v_{n[2:]}" mocap="true" pos="0 0 -5"><geom type="{kind}" size="{size}" '
                             f'rgba="{rgba}" contype="0" conaffinity="0"/></body>')
                self.objects.append(n[2:])
        xml = xml.replace("</worldbody>", "".join(parts) + "</worldbody>", 1)
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.m.geom_contype[:] = 0; self.m.geom_conaffinity[:] = 0                    # drawn, never simulated
        self.m.vis.headlight.ambient[:] = 0.35; self.m.vis.headlight.diffuse[:] = 0.35    # with the model's own light
        self.d = mujoco.MjData(self.m)
        self.robot = robot
        self.q = {s: FOLDED.copy() for s in ARM}
        self._goal = {}
        self._adr = {s: [self.m.jnt_qposadr[self.m.joint(j + ARM[s][0]).id] for j in JOINTS] for s in ARM}
        self.sync(world)

    # -- the arm ------------------------------------------------------------------
    def _place(self, side: str, q: np.ndarray):
        self.d.qpos[self._adr[side]] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.body(ARM[side][1]).xpos.copy(), self.d.body(ARM[side][2]).xpos.copy()

    def solve(self, side: str, hand: np.ndarray, level: bool = True, start=None) -> np.ndarray:
        """Joint angles that put the hand's base (the wrist-roll body) at `hand` (W), the hand lying level if asked:
        Gauss-Newton on the model's own kinematics, from a few starts, inside the joint ranges."""
        lo = np.array([self.m.jnt_range[self.m.joint(j + ARM[side][0]).id] for j in JOINTS])
        def res(q):
            jaw, wrist = self._place(side, q)
            r = jaw - hand
            return np.r_[r, 0.5 * (jaw[2] - wrist[2])] if level else r
        best, keep = None, self.d.qpos.copy()
        for q0 in ([start] if start is not None else ([0.0, 1.2, 1.6, 0.4], [0.0, 0.6, 1.0, 0.4], [0.0, 2.0, 2.4, 0.0], FOLDED)):
            q = np.array(q0, float)
            for _ in range(20 if start is not None else 60):
                r = res(q)
                J = np.column_stack([(res(q + 1e-4 * e) - r) / 1e-4 for e in np.eye(4)])
                q = np.clip(q - np.linalg.lstsq(J.T @ J + 1e-4 * np.eye(4), J.T @ r, rcond=None)[0], lo[:, 0], lo[:, 1])
            e = float(np.linalg.norm(res(q)))
            if best is None or e < best[0]:
                best = (e, q)
        self.d.qpos[:] = keep
        return best[1]

    def goal(self, action) -> np.ndarray:
        """The arm's joint angles for a BLOCK: the hand level along the bar the physics lays down, its tip where the
        bar's tip is (skills.barrier_pose), from where the robot will stand (a base move shifts the whole model)."""
        key = (action.arm, tuple(np.round(action.params["point"], 4)), action.params.get("base_dy", 0.0))
        if key not in self._goal:
            rob = skills.shifted(self.robot, action.params.get("base_dy", 0.0))
            c, yaw, u = skills.barrier_pose(rob, action.arm, action.params["point"])
            tip = c + u * skills.BARRIER_HALF[0]
            hand = tip - u * 0.10                       # the hand's base, a hand's length behind its tip
            hand[2] = max(hand[2], 0.03)
            self._goal[key] = self.solve(action.arm, hand - self._base_shift(action))
        return self._goal[key]

    def _base_shift(self, action) -> np.ndarray:
        dy = action.params.get("base_dy", 0.0) if action is not None else 0.0
        return (skills.shifted(self.robot, dy).shoulders_W["left"] - self.robot.shoulders_W["left"]) if dy else np.zeros(3)

    # -- one frame ----------------------------------------------------------------
    def sync(self, world, action=None, t: float = 0.0, back: bool = False, hand=None) -> None:
        """Objects where the physics has them; the acting arm t seconds into its motion (0 = at rest, t_exec and
        later = in place), on a straight line in joint space; back = on its way home after being called off."""
        for k in self.objects:                         # world: the physics world, or {id: (position, quaternion)}
            mid = self.m.body("v_" + k).mocapid[0]
            pos, quat = world[k] if isinstance(world, dict) else (world.d.body(k).xpos, world.d.body(k).xquat)
            self.d.mocap_pos[mid], self.d.mocap_quat[mid] = pos, quat
        for s in ARM:
            self.d.qpos[self._adr[s]] = FOLDED
        if action is not None and action.skill == "BLOCK":
            f = float(np.clip(t / max(action.t_exec, 1e-6), 0.0, 1.0))
            f = f * f * (3 - 2 * f)
            self.d.qpos[self._adr[action.arm]] = FOLDED + f * (self.goal(action) - FOLDED)
            # a base move carries the whole robot sideways (the model's own planar joints, in the chassis frame)
            sh = self._base_shift(action) * (min(1.0, t / max(skills.t_base(action.params.get("base_dy", 0.0)), 1e-6)) if action.params.get("base_dy") else 0.0)
            R = self.d.body("chassis").xmat.reshape(3, 3)
            self.d.qpos[self.m.jnt_qposadr[self.m.joint("slide_joint_x").id]] = float(R[:, 0] @ sh)
            self.d.qpos[self.m.jnt_qposadr[self.m.joint("slide_joint_y").id]] = float(R[:, 1] @ sh)
        if hand is not None:                           # (arm, where its hand's tip is): a steered hand
            side, tip = hand
            sh = self.robot.shoulders_W[side]
            u = np.r_[(tip - sh)[:2], 0.0]; u /= np.linalg.norm(u) + 1e-9
            self._last = getattr(self, "_last", {})
            q = self.solve(side, np.asarray(tip, float) - u * 0.10, level=False, start=self._last.get(side))
            self._last[side] = q
            self.d.qpos[self._adr[side]] = q
        mujoco.mj_forward(self.m, self.d)
