"""One interface between a method and the world it acts in (12/2).

A method only ever sees a Backend: it is handed observations, it answers with a decision, the backend carries the
action out and says how the trial ended. The simulated table (backends.sim), the real robot (backends.real) and a
recorded trial played back (backends.replay) implement the same four calls, and run_trial() below is the only trial
loop there is - so what is verified in simulation is the code that runs on the robot.

    be = SimBackend(...) | RealBackend(...)        # be.robot: where the robot stands (skills.RobotPose)
    m = methods.make("pglpa", be.robot)
    rec = run_trial(be, m, scenario)

Backend:
    robot            skills.RobotPose, known once the backend is built
    now()            s on the trial's clock
    observe()        the next perception tick as an Obs, or None when this tick gives nothing to decide on
                     (no localisation yet; in simulation: the method was still computing when the frame came)
    spent(s)         the method took s seconds to answer the last observation (simulation moves the world on by it;
                     on the robot the time has passed by itself)
    act(action, m)   start carrying the action out; does not block
    cancel()         (optional) call the hand back from an action under way
    finish(scen, acted) -> {"outcome": {...}, "success": bool | None}   run the trial out and judge it
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .types import SceneBelief, to_jsonable

BENIGN = ("S3", "S5B")                 # scenarios where doing nothing is right; in every other one something
                                       # comes to harm if nobody acts


@dataclass
class Obs:
    belief: SceneBelief                # perception's answer, stamped at the image's exposure
    T_WC: np.ndarray                   # the head camera in W at that frame
    K: np.ndarray                      # its intrinsics
    image: Callable[[], np.ndarray] | None = None     # the head's colour image (bgr), fetched only if asked
    earlier: Callable[[], tuple[np.ndarray, float] | None] | None = None   # (an image ~0.3 s before, that gap in s)
    age: float = 0.18                  # s: how old the belief is as it is handed to the method (run_trial fills it)


def success(scenario: str, outcome: dict, acted, harmful: bool | None = None) -> bool | None:
    """The one rule for what counts as success, whatever produced the outcome.
    harmful: what this launch does when nobody acts, where that is known (simulation: every launch is run out once
    without the robot). Then the rule has no scenario in it: nothing may come to harm, and a launch that would have
    harmed nothing must also be left alone - the robot's hand does not touch the object ('robot_touched'; a hand
    that started out and was called back in time has left it alone).
    Without it (the robot, a recording): by the scenario, as set up by hand."""
    if harmful is not None:
        harm = outcome["harm"] if "harm" in outcome else (outcome["touched"] or outcome["fell"])
        if harmful:
            return not harm
        return not harm and not outcome.get("robot_touched", acted is not None)
    if scenario in BENIGN:                             # right = the robot did nothing
        return acted is None
    if outcome.get("fell") is None and outcome.get("touched") is None:
        return None
    if scenario in ("S2", "S2L", "S2X"):
        return not outcome["touched"]
    if scenario == "S5H":                              # the bump: neither can may leave the table
        return not outcome["fell"] and not outcome.get("fell_other", False)
    return not outcome["fell"]


def run_trial(be, method, scenario: str, until: float, on_step=None) -> dict:
    """One trial of one method against one backend, until the backend clock reads `until`. on_step(obs, result,
    compute_s) is the caller's logger."""
    acted, decisions, called_back = None, [], None
    while be.now() < until:
        obs = be.observe()
        if obs is None:
            continue
        if acted is not None and not getattr(method, "streaming", False):   # under way: look again, and call the hand back if the
            if called_back is None and hasattr(be, "cancel"):        # harm it went out for is no longer coming
                w0 = time.perf_counter()
                still = method.recheck(obs)
                be.spent(time.perf_counter() - w0)
                if still is False:
                    be.cancel()
                    called_back = round(be.now(), 2)
            continue
        obs.age = be.now() - obs.belief.stamp
        w0 = time.perf_counter()
        res = method.step(obs)
        compute = time.perf_counter() - w0
        be.spent(compute)
        if on_step is not None:
            on_step(obs, res, compute)
        if res.decision is not None and res.decision.path != "dismiss_graph":
            decisions.append({"t": round(be.now(), 2), "path": res.decision.path, "reason": res.decision.reason[:160],
                              "compute": round(compute, 2),
                              "n_cand": len(res.screen.candidates) if res.screen is not None else None})
        if res.action is not None:
            be.act(res.action, method)
            if acted is not None:                      # a policy that steers at every tick: one more step of it
                acted["steps"] = acted.get("steps", 1) + 1
                continue
            a, scr = res.action, res.screen
            acted = {"t": be.now(), "path": res.decision.path, "skill": a.skill, "arm": a.arm,
                     "base_dy": a.params.get("base_dy", 0.0), "reason": res.decision.reason, "params": dict(a.params),
                     "t_exec": a.t_exec, "frame_age": be.now() - obs.belief.stamp,
                     "belief": {o.id: {"p": o.p.tolist(), "v": o.twist_W[:3].tolist()} for o in obs.belief.objects}}
            if scr is not None:
                acted.update(p_null=scr.p_null, tau=scr.tau,
                             p_harm=[o.p_harm for c, o in scr.candidates if c is a] or None)
    end = be.finish(scenario, acted)
    return to_jsonable({"scenario": scenario, "method": method.name, "acted": acted, "decisions": decisions,
                        "called_back": called_back, "calls": method.calls, **end})
