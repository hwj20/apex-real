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
V_HARM = 0.01        # m/s: any moving touch. (Until 12/2 night 0.10, "a knock"; but a trial is scored by whether
                     # the bottle was touched at all - on the robot that is what can be seen - and with cans that
                     # slow down as real ones do, many arrive below 0.10: harm by the score, harmless to the method.)
N_SAMPLES = 8         # 12/1 sim sweep on 100 launches x 5 scenarios: N = 1 / 4 / 8 / 16 -> 441 / 433 / 470 / 438 of 500
                      # (Stage I 0.09 / 0.13 / 0.26 / 0.42 s: at these deadlines 16 samples cost more time than they give)


@dataclass
class Screen:
    p_null: float
    tau: float                                   # s from the belief's stamp
    hazard: str | None                           # the body most often harmed
    candidates: list[tuple[Action, OutcomeDescriptor]]
    null_rollouts: rollout.Rollouts
    seconds: float = 0.0
    window: float = np.inf                       # s from the stamp: the candidates' rollouts ran this long
    p_null_w: float = np.nan                     # do-nothing harm within that window (what a candidate must beat)


def harm_events(events, weights: graph.Weights, belief: SceneBelief, mover: str | None = None) -> list:
    """mover (with a robot body in the rollout): the one object the robot's body may touch - it is there to stop
    it. Its touching anything else is harm done by the robot itself."""
    out = []
    objs = {o.id: o for o in belief.objects}
    for e in events:
        if e.kind == "fall" and weights(objs[e.a], "fall") >= W_HARM:
            out.append(e)
        elif e.kind == "contact" and e.b in objs and e.speed > V_HARM:
            if max(weights(objs[e.a], objs[e.b]), weights(objs[e.b], objs[e.a])) >= W_HARM:
                out.append(e)
        elif e.kind == "contact" and e.b not in objs and mover is not None and e.a != mover:
            out.append(e)
    return out


def half_width(o, d) -> float:
    """The body's half extent across the direction d (2,) of its motion, in the table plane: a lying can's half
    length when it rolls, its radius when it stands."""
    g = o.geom
    if g.kind != "cylinder":
        return g.radius_xy()
    n = np.array([-d[1], d[0], 0.0]) / (np.linalg.norm(d) + 1e-9)
    c = abs(float(o.T_WO[:3, 2] @ n))
    return float(c * g.size[1] + np.sqrt(max(0.0, 1.0 - c * c)) * g.size[0])


def _p_and_tau(R: rollout.Rollouts, weights, belief, mover: str | None = None):
    times, who = [], []
    for ev in R.events:
        h = harm_events(ev, weights, belief, mover)
        if h:
            first = min(h, key=lambda e: e.t)
            times.append(first.t)
            who.append(first.a)
    p = len(times) / max(1, len(R.events))
    tau = float(np.quantile(times, TAU_Q)) if times else np.inf
    hazard = max(set(who), key=who.count) if who else None
    return p, tau, hazard


def mover_of(R: rollout.Rollouts, weights, belief, hazard: str) -> str:
    """Whose path the robot acts on: in a knock, the body of the pair that moves; in a fall, the falling body itself.
    (12/1 sim S2: the pair's first name was the standing bottle, so every barrier was put where the bottle stands.)"""
    who = []
    for i, ev in enumerate(R.events):
        h = harm_events(ev, weights, belief)
        if h:
            e = min(h, key=lambda e: e.t)
            k = int(np.searchsorted(R.times, e.t))
            # ... among the bodies the rollouts moved: one the focused subgraph left standing has no path to act on
            # (12/3, state perception, seed 5 hit-or-miss #8: the subgraph held only the bottle, the rollouts had the
            # bottle touch the standing can, the can was the faster in the belief, and its track did not exist)
            pair = [x for x in (e.a, e.b) if x in R.tracks] if e.kind == "contact" else [e.a]
            # ... and of those, the one that has come the farthest when it happens (12/3: until now the faster one
            # in the belief; a can lying still that another will send into the bottle is as still there as the bottle)
            who.append(max(pair, key=lambda x: float(np.linalg.norm((R.tracks[x][i][min(k, len(R.times) - 1)]
                                                                     - R.tracks[x][i][0])[:2]))))
    return max(set(who), key=who.count) if who else hazard


def describe(a, body, R, belief, weights, hazard, tau, lag) -> OutcomeDescriptor:
    """Eq. 4 for one candidate from its rollouts."""
    p, _, _ = _p_and_tau(R, weights, belief, mover=hazard)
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
    return OutcomeDescriptor(p_harm=p, time_margin=tau - (lag + skills.T_PLAN + a.t_exec), min_clearance=clear,
                             peak_torque_ratio=0.0, side_effects=sorted(set(side)))


def screen(belief: SceneBelief, sub: graph.Subgraph, weights: graph.Weights, robot: skills.RobotPose | None,
           n: int = N_SAMPLES, horizon: float = graph.HORIZON, seed: int = 0, lag: float = skills.T_LAG,
           least_decel: bool = False) -> Screen:
    """lag: s from the belief's stamp to the command (the frame's age + this decision's own time; skills.T_LAG)."""
    import time
    t0 = time.time()
    dyn = [b for b in sub.bodies if any(o.id == b for o in belief.objects)]
    R0 = rollout.run(belief, dyn, n=n, horizon=horizon, seed=seed, least_decel=least_decel)
    p_null, tau, hazard = _p_and_tau(R0, weights, belief)
    cands, H, p_w = [], horizon, p_null
    if p_null >= ETA and robot is not None and hazard is not None:
        # the hazard body's mean do-nothing track, cut where it leaves the table
        mover = mover_of(R0, weights, belief, hazard)
        # ... in the futures in which harm happens: those are the ones an action is for (12/2: with futures in
        # which the can stops by itself mixed in, the mean track was short and slow, and the hand was put where
        # the cans that roll on had long passed)
        bad = [i for i, ev in enumerate(R0.events) if harm_events(ev, weights, belief)]
        track = R0.tracks[mover][bad].mean(axis=0)
        obj = belief.by_id(mover)
        # only the hopeless are dropped here: an action still on its way when, in the LATEST harmful future, the
        # body is already past the action's own point (frac of the way to the event). Whether one that arrives late in some futures (or sweeps the path on its way) helps is the
        # rollouts' call (12/1 sim: cut at the early quantile, every S1 block was dropped while the same block,
        # executed by Reactive-TTC, saved the can 3/3).
        t_harm = [min(h, key=lambda e: e.t).t for h in (harm_events(ev, weights, belief) for ev in R0.events) if h]
        late = max(t_harm, default=tau)
        # where to put the hand: along the MEAN track, at fractions of the MEDIAN event time. At the early quantile
        # the mean track has not got to the edge yet, so every barrier sat short of it, further from the robot and
        # out of reach (12/1 sim: 'no reachable action' for the first 0.5-1.5 s of S1, then too late; the same
        # can was stopped by Reactive-TTC, which aims at the crossing itself)
        t_mid = float(np.median(t_harm)) if t_harm else tau
        # which way it goes: over the first stretch of its motion (a body that lies still until something sets it
        # going, 12/3, has none before that)
        moving = np.linalg.norm(np.diff(track[:, :2], axis=0), axis=1) > 0.005 * (R0.times[1] - R0.times[0])
        k0 = int(np.argmax(moving))                     # 0 for a body already under way
        d = (track[min(len(track) - 1, k0 + 100)] - track[k0])[:2]
        acts = [a for a in skills.candidates(robot, track, R0.times, t_mid, obj.geom.radius_xy(),
                                             half_width=half_width(obj, d), lead=lag, late=late)
                if a.params.get("frac", 1.0) * late - (lag + skills.T_PLAN + a.t_exec) > 0]
        bodies = [skills.body_for(robot, a, lag) for a in acts]
        # the candidates are rolled out over the whole horizon, as doing nothing is: an action is judged by all it
        # causes, not only by whether the harm it was meant for is gone at the moment that harm was due. (12/2: in
        # a window ending 0.5 s after the median harm, a hand still advancing when the can met it batted the can
        # back at 15 cm/s, the can crossed the table and fell off the far side 5 s later, and the candidate read
        # 'harm in 0% of futures'.)
        H = horizon
        p_w = sum(t <= H for t in t_harm) / max(1, len(R0.events))
        Rs = rollout.run(belief, dyn, n=n, horizon=H, seed=seed, variants=[[bd] for bd in bodies]) if acts else []
        for a, body, R in zip(acts, bodies, Rs):
            cands.append((a, describe(a, body, R, belief, weights, mover, tau, lag)))
    return Screen(p_null, tau, hazard, cands, R0, time.time() - t0, window=H, p_null_w=p_w)
