"""Stage I: counterfactual screening (paper Sec. IV-C).

1. Is there a hazard? N rollouts under 'do nothing'; p_null = the share with a harm event, tau = a conservative
   (early) quantile of when it happens. p_null < ETA: dismissed, the robot carries on.
2. What could be done? Each candidate of the skill grid (skills.candidates) is rolled out on the same N samples
   (the same seed) with the robot's paddle following its nominal motion -> an OutcomeDescriptor (Eq. 4).
   Candidates with a negative time margin are dropped.

Harm (the physical half of h, Eq. 1): a fall of a body whose fall edge weighs >= W_HARM, or a contact between two
non-robot bodies whose pair weighs >= W_HARM at a relative speed above V_HARM. The semantic half (is it undesirable)
lives in those weights (graph.Weights: the language model's cached judgment per label pair).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import graph, skills
from .sim import rollout
from .types import Action, OutcomeDescriptor, SceneBelief

ETA = 0.3            # p_null below this: no hazard
TAU_Q = 0.2          # tau = this quantile of the harm times (early: conservative)
W_HARM = 0.5
V_HARM = 0.10        # m/s
N_SAMPLES = 16


@dataclass
class Screen:
    p_null: float
    tau: float                                   # s from the belief's stamp
    hazard: str | None                           # the body most often harmed
    candidates: list[tuple[Action, OutcomeDescriptor]]
    null_rollouts: rollout.Rollouts
    seconds: float = 0.0


def harm_events(events, weights: graph.Weights, belief: SceneBelief) -> list:
    out = []
    objs = {o.id: o for o in belief.objects}
    for e in events:
        if e.kind == "fall" and weights(objs[e.a], "fall") >= W_HARM:
            out.append(e)
        elif e.kind == "contact" and e.b in objs and e.speed > V_HARM:
            if max(weights(objs[e.a], objs[e.b]), weights(objs[e.b], objs[e.a])) >= W_HARM:
                out.append(e)
    return out


def _p_and_tau(R: rollout.Rollouts, weights, belief):
    times, who = [], []
    for ev in R.events:
        h = harm_events(ev, weights, belief)
        if h:
            first = min(h, key=lambda e: e.t)
            times.append(first.t)
            who.append(first.a)
    p = len(times) / max(1, len(R.events))
    tau = float(np.quantile(times, TAU_Q)) if times else np.inf
    hazard = max(set(who), key=who.count) if who else None
    return p, tau, hazard


def describe(a, body, R, belief, weights, hazard, tau) -> OutcomeDescriptor:
    """Eq. 4 for one candidate from its rollouts."""
    p, _, _ = _p_and_tau(R, weights, belief)
    side, clear = [], np.inf
    Q = np.array([body.path(t) for t in R.times])
    for ev in R.events:
        for e in ev:
            if e.kind == "contact" and e.b == body.name and e.a != hazard:
                side.append(f"touches {e.a}")
    for k, trk in R.tracks.items():
        if k != hazard:
            clear = min(clear, float(np.min(np.linalg.norm(trk.mean(0) - Q, axis=1))))
    for o in belief.objects:
        if o.id not in R.tracks and o.id != hazard:
            clear = min(clear, float(np.min(np.linalg.norm(Q - o.p, axis=1))) - o.geom.radius_xy())
    return OutcomeDescriptor(p_harm=p, time_margin=tau - (skills.T_PLAN + a.t_exec), min_clearance=clear,
                             peak_torque_ratio=0.0, side_effects=sorted(set(side)))


def screen(belief: SceneBelief, sub: graph.Subgraph, weights: graph.Weights, robot: skills.RobotPose | None,
           n: int = N_SAMPLES, horizon: float = graph.HORIZON, seed: int = 0) -> Screen:
    import time
    t0 = time.time()
    dyn = [b for b in sub.bodies if any(o.id == b for o in belief.objects)]
    R0 = rollout.run(belief, dyn, n=n, horizon=horizon, seed=seed)
    p_null, tau, hazard = _p_and_tau(R0, weights, belief)
    cands = []
    if p_null >= ETA and robot is not None and hazard is not None:
        # the hazard body's mean do-nothing track, cut where it leaves the table
        track = R0.tracks[hazard].mean(axis=0)
        H = min(horizon, tau + 0.5)
        obj = belief.by_id(hazard)
        # only the hopeless are dropped here: an action still on its way when the LATEST harmful future has
        # happened. Whether one that arrives late in some futures (or sweeps the path on its way) helps is the
        # rollouts' call (12/1 sim: cut at the early quantile, every S1 block was dropped while the same block,
        # executed by Reactive-TTC, saved the can 3/3).
        t_harm = [min(h, key=lambda e: e.t).t for h in (harm_events(ev, weights, belief) for ev in R0.events) if h]
        late = max(t_harm, default=tau)
        # where to put the hand: along the MEAN track, at fractions of the MEDIAN event time. At the early quantile
        # the mean track has not got to the edge yet, so every barrier sat short of it, further from the robot and
        # out of reach (12/1 sim: 'no reachable action' for the first 0.5-1.5 s of S1, then too late; the same
        # can was stopped by Reactive-TTC, which aims at the crossing itself)
        t_mid = float(np.median(t_harm)) if t_harm else tau
        acts = [a for a in skills.candidates(robot, track, R0.times, t_mid, obj.geom.radius_xy())
                if late - (skills.T_PLAN + a.t_exec) > 0]
        bodies = [skills.body_for(robot, a) for a in acts]
        Rs = rollout.run(belief, dyn, n=n, horizon=H, seed=seed, variants=[[bd] for bd in bodies]) if acts else []
        for a, body, R in zip(acts, bodies, Rs):
            cands.append((a, describe(a, body, R, belief, weights, hazard, tau)))
    return Screen(p_null, tau, hazard, cands, R0, time.time() - t0)
