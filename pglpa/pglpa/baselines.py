"""Baselines of Table II (plan §6) that are not variants of the pipeline: VLM-direct. (Reactive-TTC lives in
pipeline.reactive_ttc; LLM+Graph is pipeline method 'llm_graph'.)

VLM-direct: the vision-language model sees the head camera's image and the skill list and answers with a skill
call directly - no graph, no rollouts. Its target is a pixel; the pixel's ray meets the table (z = the barrier's
or the contact's height) in W through the same camera pose the other methods use, and the same skills execute it.
"""
from __future__ import annotations

import base64
import json
import os

import cv2
import numpy as np
import requests

from . import llm, skills
from .pipeline import StepResult
from .timing import StageTimer
from .types import Action, Decision

SCHEMA = {
    "type": "object",
    "properties": {
        "intervene": {"type": "boolean"},
        "reason": {"type": "string", "maxLength": 300},
        "skill": {"type": "string", "enum": ["BLOCK", "PUSH"]},
        "arm": {"type": "string", "enum": ["left", "right"]},
        "u": {"type": "integer", "minimum": 0},
        "v": {"type": "integer", "minimum": 0},
        "push_direction": {"type": "string", "enum": ["left", "right", "away from the robot", "toward the robot"]},
    },
    # push_direction is not required: asked for it after a BLOCK call the model would not write it, the grammar would
    # not let it close the object, and it filled its token budget with whitespace (12/2: 17% of one-frame and 48% of
    # two-frame replies lost that way, some of them 'intervene: true')
    "required": ["intervene", "reason", "skill", "arm", "u", "v"],
}

PROMPT = ("You control a two-armed robot standing at a table; this is its head camera's view ({w} x {h} pixels). "
          "The robot is busy with its own task. If something on the table is about to come to harm (falling off, "
          "being hit), it can step in with one skill:\n"
          "- BLOCK: lower one arm onto the table so the forearm stops a moving object. Give the pixel (u, v) on the "
          "table where the arm's hand should go.\n"
          "- PUSH: push an object with one hand. Give the pixel (u, v) of the object and the push direction.\n"
          "Its left arm is on the robot's left, the right arm on its right. Should it step in? Answer intervene "
          "(true/false), a one-sentence reason, and the skill call (fill every field; they are ignored if intervene "
          "is false).")


def _ray_to_plane(T_WC, K, uv, h):
    d = T_WC[:3, :3] @ (np.linalg.inv(K) @ np.r_[uv, 1.0])
    o = T_WC[:3, 3]
    return o + d * (h - o[2]) / d[2]


def vlm_direct(frame: dict, T_WC: np.ndarray, robot: skills.RobotPose, belief=None, prev: dict | None = None,
               ) -> StepResult:
    """prev: an earlier frame {'bgr', 'dt' (s before `frame`)}: the two-frame variant, which can see motion (12/1 sim:
    from one frame the model answered 'the objects are stationary' in all 120 trials and never acted)."""
    T = StageTimer()
    bgr = frame["bgr"]
    h, w = bgr.shape[:2]
    jpg = lambda im: cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()    # noqa: E731
    prompt = PROMPT.format(w=w, h=h)
    images = jpg(bgr)
    if prev is not None:
        prompt = (f"Two views from the same camera: the first was taken {prev['dt']:.1f} s before the second, which "
                  "is the view now; compare them to see what is moving. Pixels refer to the second image. ") + prompt
        images = [jpg(prev["bgr"]), jpg(bgr)]
    with T("llm"):
        try:
            ans, raw, dt = llm.chat_json(prompt, SCHEMA, max_tokens=300, image_jpg=images)
        except ValueError as e:                        # 12/1: a reply cut off mid-JSON: no decision this tick
            return StepResult(Decision(False, f"unreadable reply ({type(e).__name__})", None, path="dismiss_llm"),
                              None, llm_record={"error": str(e)[:300]}, timing=T.records)
    rec = {"prompt": prompt, "raw": raw, "parsed": ans, "latency_s": dt, "model": llm.MODEL}
    if not ans["intervene"]:
        return StepResult(Decision(False, ans["reason"], None, path="dismiss_llm"), None, llm_record=rec,
                          timing=T.records)
    uv = np.array([ans["u"], ans["v"]], float)
    arm = ans["arm"]
    if ans["skill"] == "BLOCK":
        p = _ray_to_plane(T_WC, frame["K"], uv, skills.BLOCK_Z)
        a = Action("BLOCK", {"point": p.tolist(), "pixel": uv.tolist()}, skills.t_move(robot, arm, p), arm)
    else:
        p = _ray_to_plane(T_WC, frame["K"], uv, skills.PADDLE_HALF[2])
        fwd = robot.T_W_body[:3, 0]; left = robot.T_W_body[:3, 1]    # the robot's own directions in W
        d = {"left": left, "right": -left, "away from the robot": fwd, "toward the robot": -fwd}[ans.get("push_direction", "away from the robot")]
        a = Action("PUSH", {"contact": p.tolist(), "direction": [float(d[0]), float(d[1]), 0.0], "pixel": uv.tolist(),
                            "radius": 0.03}, skills.t_move(robot, arm, p), arm)
    if not skills.feasible(robot, a):
        return StepResult(Decision(True, "[out of reach: not executed] " + ans["reason"], None, path="full"), None,
                          llm_record=rec, timing=T.records)
    return StepResult(Decision(True, ans["reason"], 0, path="full"), a, llm_record=rec, timing=T.records)


# ---------------------------------------------------------------- LLM on the state, no simulation (APEX's baseline)
STATE_SCHEMA = {
    "type": "object",
    "properties": {
        "intervene": {"type": "boolean"},
        "reason": {"type": "string", "maxLength": 300},
        "arm": {"type": "string", "enum": ["left", "right"]},
        "x": {"type": "number"},
        "y": {"type": "number"},
    },
    "required": ["intervene", "reason", "arm", "x", "y"],
}

STATE_PROMPT = (
    "You control a two-armed robot standing at a table. The robot is busy with its own task. If something on the "
    "table is about to come to harm (falling off the table, being hit by another object), it can step in with one "
    "skill:\n- BLOCK(arm, x, y): lower one arm onto the table so that the forearm, a bar about {bar:.2f} m long lying "
    "across the object's path, stops a moving object at the point (x, y).\n"
    "An arm can block at points up to {reach:.2f} m from its shoulder. After the command it starts moving {start:.2f} s later "
    "and its hand travels at {speed:.2f} m/s from where it rests; this answer itself takes about a second.\n\n"
    "Current state (metres and metres per second, in the table's frame; z is up):\n{state}\n\n"
    "Should the robot step in? Answer intervene (true/false), a one-sentence reason, and the call: the arm and the "
    "point (x, y) on the table (they are ignored if intervene is false).")


def state_text(belief, robot: skills.RobotPose) -> str:
    """The scene as numbers: what a method without a simulator has to reason from."""
    L = []
    for s in belief.supports:
        L.append(f"Table top '{s.name}', corners (x, y): " + ", ".join(f"({p[0]:.2f}, {p[1]:.2f})" for p in outline(s.polygon))
                 + ". Anything whose centre passes an edge falls to the floor.")
    f = robot.T_W_body[:3, 0]
    L.append(f"The robot stands at ({robot.T_W_body[0, 3]:.2f}, {robot.T_W_body[1, 3]:.2f}) facing the direction "
             f"({f[0]:.2f}, {f[1]:.2f}).")
    for arm in ("left", "right"):
        sh, r = robot.shoulders_W[arm], robot.rest_W[arm]
        L.append(f"Its {arm} arm: shoulder at ({sh[0]:.2f}, {sh[1]:.2f}), hand resting at ({r[0]:.2f}, {r[1]:.2f}, "
                 f"{r[2]:.2f}).")
    for o in belief.objects:
        v = o.twist_W[:3]
        size = ", ".join(f"{x:.3f}" for x in o.geom.size)
        slowing = (f"; along its path it is losing {o.decel[0]:.2f} m/s every second"
                   if np.isfinite(o.decel[0]) and np.isfinite(o.decel[1]) and o.decel[0] > 0 else
                   f"; it is still being sped up and may gain up to {o.driven:.2f} m/s more" if o.driven > 0 else "")
        L.append(f"Object '{o.label}' (id {o.id}; a {o.geom.kind}, size {size}): centre at ({o.p[0]:.2f}, {o.p[1]:.2f}, "
                 f"{o.p[2]:.2f}), velocity ({v[0]:.2f}, {v[1]:.2f}){slowing}.")
    return "\n".join(L)


def outline(poly, tol: float = 0.01) -> np.ndarray:
    """The polygon without the corners that change its shape by less than tol (a measured outline has dozens of
    them a few millimetres apart): what a reader of the numbers needs."""
    P = [np.asarray(p, float) for p in poly]
    if len(P) > 1 and np.linalg.norm(P[0] - P[-1]) < 1e-6:
        P = P[:-1]
    changed = True
    while changed and len(P) > 3:
        changed = False
        for i in range(len(P)):
            a, b, c = P[i - 1], P[i], P[(i + 1) % len(P)]
            ac = c - a
            d = np.linalg.norm(b - a) if np.linalg.norm(ac) < 1e-9 else abs(ac[0] * (b - a)[1] - ac[1] * (b - a)[0]) / np.linalg.norm(ac)
            if d < tol:
                P.pop(i); changed = True
                break
    return np.array(P)


def block_reach(robot: skills.RobotPose) -> float:
    """How far from its shoulder an arm can lay its forearm down: from the arm's kinematics, as the methods with a
    simulator know it (skills.block_targets). (Until 12/2 night the prompt said 0.36 m, the arm's length; a level
    forearm gets to 0.32, and points named between the two were turned down as out of reach.)"""
    r = [np.linalg.norm(skills.block_targets(robot, arm)[:, :2] - robot.shoulders_W[arm][:2], axis=1).max()
         for arm in ("left", "right") if len(skills.block_targets(robot, arm))]
    return float(min(r)) if r else skills.REACH


def llm_state(belief, robot: skills.RobotPose) -> StepResult:
    """The language model with the state as text and no rollouts: it has to work out by itself whether harm is
    coming, where and when, and name the arm and the point. The same skill, reach check and executor as the others."""
    T = StageTimer()
    prompt = STATE_PROMPT.format(bar=2 * skills.BARRIER_HALF[0], reach=block_reach(robot), start=skills.ARM_START,
                                 speed=skills.ARM_SPEED, state=state_text(belief, robot))
    with T("llm"):
        try:
            ans, raw, dt = llm.chat_json(prompt, STATE_SCHEMA, max_tokens=300)
        except ValueError as e:
            return StepResult(Decision(False, f"unreadable reply ({type(e).__name__})", None, path="dismiss_llm"),
                              None, llm_record={"error": str(e)[:300]}, timing=T.records)
    rec = {"prompt": prompt, "raw": raw, "parsed": ans, "latency_s": dt, "model": llm.MODEL}
    if not ans["intervene"]:
        return StepResult(Decision(False, ans["reason"], None, path="dismiss_llm"), None, llm_record=rec,
                          timing=T.records)
    arm, p = ans["arm"], np.array([ans["x"], ans["y"], skills.BLOCK_Z])
    a = Action("BLOCK", {"point": p.tolist()}, skills.t_move(robot, arm, p), arm)
    if not skills.feasible(robot, a):
        return StepResult(Decision(True, "[out of reach: not executed] " + ans["reason"], None, path="full"), None,
                          llm_record=rec, timing=T.records)
    return StepResult(Decision(True, ans["reason"], 0, path="full"), a, llm_record=rec, timing=T.records)


# ---------------------------------------------------------------- a vision-language-action model, zero-shot
VLA_URL = os.environ.get("PGLPA_VLA_URL", "http://127.0.0.1:8003")
VLA_INSTRUCTION = "stop the object on the table from falling off or hitting another object"
VLA_STEP = 0.16        # s: one action per perception tick


class VLAHand:
    """OpenVLA (the released 7B weights, no fine-tuning) steering the robot's right hand (12/3). At every tick it
    is shown the head camera's view, with the robot's own arm in it, and one instruction for every scenario; its
    answer is an end-effector displacement in the robot's frame (x forward, y left, z up; un-normalised with the
    statistics of one of its training sets), which moves the hand's target by that much, no faster than the arm
    moves and no farther than it reaches. The hand starts where the arm rests."""

    def __init__(self, robot: skills.RobotPose, arm: str = "right", unnorm_key: str = "bridge_orig"):
        self.robot, self.arm, self.key = robot, arm, unnorm_key
        self.hand = np.array(robot.rest_W[arm], float)

    def step(self, bgr: np.ndarray) -> StepResult:
        T = StageTimer()
        jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        with T("vla"):
            r = requests.post(f"{VLA_URL}/act", headers={"Authorization": f"Bearer {llm._api_key()}"},
                              json={"image": base64.b64encode(jpg).decode(), "instruction": VLA_INSTRUCTION,
                                    "unnorm_key": self.key}, timeout=30)
            r.raise_for_status()
            a = r.json()
        fwd, left = self.robot.T_W_body[:3, 0], self.robot.T_W_body[:3, 1]
        d = fwd * a["action"][0] + left * a["action"][1] + np.array([0.0, 0.0, 1.0]) * a["action"][2]
        n = float(np.linalg.norm(d))
        if n > skills.ARM_SPEED * VLA_STEP:                # no faster than the arm
            d *= skills.ARM_SPEED * VLA_STEP / n
        p = self.hand + d
        sh = self.robot.shoulders_W[self.arm]
        v = p - sh
        if np.linalg.norm(v[:2]) > skills.REACH:           # no farther than it reaches
            v[:2] *= skills.REACH / np.linalg.norm(v[:2])
        p = sh + v
        p[2] = float(np.clip(p[2], -0.12, 0.30))
        self.hand = p
        act = Action("HAND", {"point": p.tolist()}, VLA_STEP, self.arm)
        return StepResult(Decision(True, "vla step", 0, path="full"), act,
                          llm_record={"action": a["action"], "latency_s": a.get("seconds")}, timing=T.records)


# ---------------------------------------------------------------- a rule written by the language model itself
RULE_PROMPT = (
    "You control a two-armed robot standing at a table. The robot is busy with its own task. If something on the "
    "table is about to come to harm (falling off the table, being hit by another object), it can step in with one "
    "skill:\n- BLOCK(arm, x, y): lower one arm onto the table so that the forearm, a bar about {bar:.2f} m long lying "
    "across the object's path, stops a moving object at the point (x, y).\n"
    "An arm can block at points up to {reach:.2f} m from its shoulder. After the command it starts moving {start:.2f} s "
    "later and its hand travels at {speed:.2f} m/s from where it rests.\n\n"
    "Write a Python function decide(state) that is called about six times per second and decides whether the robot "
    "steps in now. state is a dict (metres and metres per second, in the table's frame; z is up):\n"
    "  state['table']: the table top's corners [[x, y], ...]; anything whose centre passes an edge falls to the floor\n"
    "  state['robot']: {{'shoulders': {{'left': [x, y], 'right': [x, y]}}, 'rest': {{'left': [x, y, z], 'right': [x, y, z]}}, "
    "'reach': m, 'arm_start': s, 'arm_speed': m/s}}\n"
    "  state['objects']: a list of {{'id': str, 'label': str (e.g. 'glass bottle'), 'kind': 'cylinder' | 'box' | 'sphere', "
    "'size': [m, ...], 'p': [x, y, z], 'v': [vx, vy], 'decel': m/s^2 it is losing along its path or None if not known, "
    "'driven': m/s it may still gain while it is being pushed (0 if it is not)}}\n"
    "decide returns None to do nothing, or {{'arm': 'left' or 'right', 'x': float, 'y': float}} to block at that point. "
    "Use only the math module. Answer with the code of the function and nothing else.")
_SAFE = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k) for k in
         ("abs", "min", "max", "range", "len", "sum", "float", "int", "sorted", "enumerate", "zip", "any", "all",
          "round", "list", "dict", "tuple", "set", "bool", "str", "isinstance", "map", "filter", "reversed", "pow",
          "ValueError", "ZeroDivisionError", "TypeError", "KeyError", "IndexError", "Exception")}
_RULE = {}


def state_dict(belief, robot: skills.RobotPose) -> dict:
    """The scene as numbers, as state_text gives it, for a program to read."""
    objs = []
    for o in belief.objects:
        known = np.isfinite(o.decel[0]) and np.isfinite(o.decel[1]) and o.decel[0] > 0
        objs.append({"id": o.id, "label": o.label, "kind": o.geom.kind, "size": [float(x) for x in o.geom.size],
                     "p": [float(x) for x in o.p], "v": [float(x) for x in o.twist_W[:2]],
                     "decel": float(o.decel[0]) if known else None, "driven": float(o.driven)})
    return {"table": [[float(p[0]), float(p[1])] for p in outline(belief.supports[0].polygon)],
            "robot": {"shoulders": {a: [float(x) for x in robot.shoulders_W[a][:2]] for a in ("left", "right")},
                      "rest": {a: [float(x) for x in robot.rest_W[a]] for a in ("left", "right")},
                      "reach": block_reach(robot), "arm_start": skills.ARM_START, "arm_speed": skills.ARM_SPEED},
            "objects": objs}


def _code_of(reply: str) -> str:
    """The program in a reply: the first fenced block if there is one, else the reply itself."""
    import re
    m = re.search(r"```(?:python)?\s*\n(.*?)```", reply, re.S)
    return (m.group(1) if m else reply).strip() + "\n"


RULE_TRIES = ((0.0, 0.0, None), (0.5, 0.4, 1), (0.5, 0.4, 2), (0.5, 0.4, 3), (0.5, 0.4, 4))   # temperature, frequency penalty, seed
_PROBE = {"table": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.6], [0.0, 0.6]],
          "robot": {"shoulders": {"left": [0.3, -0.25], "right": [0.7, -0.25]}, "rest": {"left": [0.3, -0.2, -0.1], "right": [0.7, -0.2, -0.1]},
                    "reach": 0.32, "arm_start": 0.11, "arm_speed": 0.23},
          "objects": [{"id": "a", "label": "ball", "kind": "sphere", "size": [0.03], "p": [0.5, 0.4, 0.03], "v": [0.0, -0.2], "decel": None, "driven": 0.0},
                      {"id": "b", "label": "cup", "kind": "cylinder", "size": [0.04, 0.05], "p": [0.2, 0.3, 0.05], "v": [0.0, 0.0], "decel": None, "driven": 0.0}]}


def _usable(code: str) -> str | None:
    """None if the program compiles, defines decide and answers a made-up state with None or a call; else why not.
    It is not asked whether the answer is a good one."""
    import math
    ns = {"__builtins__": dict(_SAFE), "math": math, "__import__": None}
    ns["__builtins__"]["__import__"] = lambda name, *a, **k: math if name == "math" else (_ for _ in ()).throw(ImportError(name))
    try:
        exec(compile(code, "<rule>", "exec"), ns)                        # noqa: S102 - the model's own rule
        out = ns["decide"](json.loads(json.dumps(_PROBE)))
        if out is not None and not (isinstance(out, dict) and {"arm", "x", "y"} <= set(out)):
            return f"decide returned {type(out).__name__}"
    except Exception as e:                                               # noqa: BLE001
        return repr(e)[:160]
    return None


def rule_code(robot: skills.RobotPose) -> str:
    """The rule's program: asked of the language model once (the model that decides in the loop, llm.MODEL) and
    kept. The first answer that runs is taken - at temperature 0 first, then sampled (12/3: at temperature 0 the 8B
    began a sound program and then wrote one comment line over and over to the end of its budget). Nobody edits it,
    and no answer is chosen for how well it does."""
    c = llm._cache()
    key = f"rulecode|{llm.MODEL}|v2"
    if key not in c:
        prompt = RULE_PROMPT.format(bar=2 * skills.BARRIER_HALF[0], reach=block_reach(robot), start=skills.ARM_START,
                                    speed=skills.ARM_SPEED)
        tries, code = [], ""
        for temp, pen, seed in RULE_TRIES:
            code = _code_of(llm.chat_text(prompt, max_tokens=2500, temperature=temp, frequency_penalty=pen, seed=seed))
            why = _usable(code)
            tries.append({"temperature": temp, "frequency_penalty": pen, "seed": seed, "lines": code.count("\n"), "unusable": why})
            if why is None:
                break
        c[key] = {"code": code if tries[-1]["unusable"] is None else "", "tries": tries}
        llm._save(c)
    return c[key]["code"]


def llm_rule(belief, robot: skills.RobotPose) -> StepResult:
    """A rule that the language model wrote for itself (12/3, the user's point: a rule written by us after seeing the
    scenarios is not a fair stand-in for 'a rule'): its program is run at every tick on the state; the same reach
    check and executor as the others. A program that fails on a state does nothing at that tick."""
    T = StageTimer()
    if "fn" not in _RULE:
        import math
        ns = {"__builtins__": dict(_SAFE), "math": math}
        ns["__builtins__"]["__import__"] = lambda name, *a, **k: math if name == "math" else (_ for _ in ()).throw(ImportError(name))
        try:
            exec(compile(rule_code(robot), "<rule>", "exec"), ns)       # noqa: S102 - the model's own rule
            _RULE["fn"] = ns.get("decide")
        except Exception as e:                                           # noqa: BLE001
            _RULE["fn"], _RULE["error"] = None, repr(e)[:200]
    if _RULE["fn"] is None:
        return StepResult(Decision(False, "the rule's program is not usable: " + _RULE.get("error", "no decide()"), None,
                                   path="dismiss_graph"), None, timing=T.records)
    with T("rule"):
        try:
            out = _RULE["fn"](state_dict(belief, robot))
        except Exception as e:                                           # noqa: BLE001
            return StepResult(Decision(False, f"rule error: {repr(e)[:120]}", None, path="dismiss_llm"), None,
                              timing=T.records)
    if not out:
        return StepResult(Decision(False, "rule: nothing to do", None, path="dismiss_graph"), None, timing=T.records)
    try:
        arm, p = out["arm"], np.array([float(out["x"]), float(out["y"]), skills.BLOCK_Z])
        a = Action("BLOCK", {"point": p.tolist()}, skills.t_move(robot, arm, p), arm)
        ok = arm in ("left", "right") and skills.feasible(robot, a)
    except Exception as e:                                               # noqa: BLE001
        return StepResult(Decision(False, f"rule: unusable answer ({repr(e)[:80]})", None, path="dismiss_llm"), None,
                          timing=T.records)
    if not ok:
        return StepResult(Decision(True, "[out of reach: not executed] rule", None, path="full"), None, timing=T.records)
    return StepResult(Decision(True, "rule written by the language model", 0, path="full"), a, timing=T.records)
