"""Baselines of Table II (plan §6) that are not variants of the pipeline: VLM-direct. (Reactive-TTC lives in
pipeline.reactive_ttc; LLM+Graph is pipeline method 'llm_graph'.)

VLM-direct: the vision-language model sees the head camera's image and the skill list and answers with a skill
call directly - no graph, no rollouts. Its target is a pixel; the pixel's ray meets the table (z = the barrier's
or the contact's height) in W through the same camera pose the other methods use, and the same skills execute it.
"""
from __future__ import annotations

import cv2
import numpy as np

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
    "required": ["intervene", "reason", "skill", "arm", "u", "v", "push_direction"],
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


def vlm_direct(frame: dict, T_WC: np.ndarray, robot: skills.RobotPose, belief=None) -> StepResult:
    T = StageTimer()
    bgr = frame["bgr"]
    h, w = bgr.shape[:2]
    with T("llm"):
        try:
            ans, raw, dt = llm.chat_json(PROMPT.format(w=w, h=h), SCHEMA, max_tokens=300,
                                         image_jpg=cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
        except ValueError as e:                        # 12/1: a reply cut off mid-JSON: no decision this tick
            return StepResult(Decision(False, f"unreadable reply ({type(e).__name__})", None, path="dismiss_llm"),
                              None, llm_record={"error": str(e)[:300]}, timing=T.records)
    rec = {"prompt": PROMPT.format(w=w, h=h), "raw": raw, "parsed": ans, "latency_s": dt, "model": llm.MODEL}
    if not ans["intervene"]:
        return StepResult(Decision(False, ans["reason"], None, path="dismiss_llm"), None, llm_record=rec,
                          timing=T.records)
    uv = np.array([ans["u"], ans["v"]], float)
    arm = ans["arm"]
    if ans["skill"] == "BLOCK":
        p = _ray_to_plane(T_WC, frame["K"], uv, skills.BARRIER_HALF[2])
        a = Action("BLOCK", {"point": p.tolist(), "pixel": uv.tolist()}, skills.t_move(robot, arm, p), arm)
    else:
        p = _ray_to_plane(T_WC, frame["K"], uv, skills.PADDLE_HALF[2])
        fwd = robot.T_W_body[:3, 0]; left = robot.T_W_body[:3, 1]    # the robot's own directions in W
        d = {"left": left, "right": -left, "away from the robot": fwd, "toward the robot": -fwd}[ans["push_direction"]]
        a = Action("PUSH", {"contact": p.tolist(), "direction": [float(d[0]), float(d[1]), 0.0], "pixel": uv.tolist(),
                            "radius": 0.03}, skills.t_move(robot, arm, p), arm)
    if not skills.feasible(robot, a):
        return StepResult(Decision(True, ans["reason"] + " [out of reach: not executed]", None, path="full"), None,
                          llm_record=rec, timing=T.records)
    return StepResult(Decision(True, ans["reason"], 0, path="full"), a, llm_record=rec, timing=T.records)
