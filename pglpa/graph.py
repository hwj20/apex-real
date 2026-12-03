"""The interaction graph and its trigger (paper Sec. IV-B, Eq. 3; plan §3 graph/).

Nodes: the objects, the robot e (not used for third-party edges yet) and the supports. Edges:
- object-object (i, j): under a constant twist, the minimum surface separation d_min over the horizon and the time
  tau it is reached (the contact time if they touch);
- object-support (i, s): tau = when i's centre leaves the support polygon, d_min = 0 if it does within the horizon.
Each edge: rho = w(c_i, c_j) * exp(-tau / tau0) * [d_min < d0]. r_t = max rho; physics runs only when r_t > theta_r,
and only on the bodies of the top-k edges.
w comes from a cache keyed by the label pair (the language model fills it once per pair: llm.vulnerability()).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .types import ObjectBelief, SceneBelief

THETA_R = 0.2       # trigger threshold on r_t; an edge with w <= THETA_R (benign) never triggers, however close
# TAU0 from the latency budget, not tuned: an edge of a clearly harmful pair (W_REF) must trigger while the full
# channel still fits, i.e. at tau = T_TRIGGER: W_REF exp(-T_TRIGGER / TAU0) = THETA_R. T_TRIGGER = M1's frame age
# 0.25 + Stage I 0.45 (12/1: budget relaxed to the measured 0.42-0.44 s) + LLM p90 1.2 + Stage II 0.3 + arm ~1.0
# + reserve 0.8 s. With 1.5 s it fired only
# below 2.4 s, too late for anything but the reflex path.
# 12/2: 5 s. With Gaussian perception in the simulated loop the velocity estimate is steady, and a 4-6 s fall first
# triggered with 4.0 s left (noisier estimates had triggered earlier by chance): frame age 0.25 + Stage I 0.3 + LLM
# 0.7-1.2 + arm 1.3-1.5 left a few tenths of a second, and nothing for a base shift (0.15 m at 0.10 m/s: 1.6 s).
# The budget with the measured arm and the base: 0.25 + 0.3 + 1.2 + 1.5 + 1.6 = 4.85 s. The rollouts and the language
# model still decide; the trigger only says when to start looking.
W_REF, T_TRIGGER = 0.8, 5.0
TAU0 = T_TRIGGER / np.log(W_REF / THETA_R)          # 3.6 s
D0 = 0.03           # m: a pass closer than this counts as a meeting
TOP_K = 3
HORIZON = 6.0       # s: the longest event time the plan designs for (the 'long' level, §2)


@dataclass
class Edge:
    i: str
    j: str                       # an object id, or the support's name for a fall edge
    kind: str                    # 'pair' | 'fall'
    tau: float
    d_min: float
    w: float
    rho: float


@dataclass
class Subgraph:
    edges: list[Edge]
    r_t: float
    bodies: list[str] = field(default_factory=list)      # the objects the rollouts treat as dynamic

    @property
    def triggered(self) -> bool:
        return self.r_t > THETA_R


class Weights:
    """w(c_i, c_j) in [0, 1] by label pair, cached. `ask(label_i, label_j_or_'fall')` fills a missing pair (the
    language model, llm.vulnerability); without it, DEFAULT decides (a protected body or a fall is worth checking)."""

    def __init__(self, ask=None):
        self.cache: dict[tuple, float] = {}
        self.ask = ask

    def __call__(self, a: ObjectBelief, b: ObjectBelief | str) -> float:
        key = (a.label, b if isinstance(b, str) else b.label)
        if key not in self.cache:
            if self.ask is not None:
                self.cache[key] = float(self.ask(*key))
            else:
                prot = isinstance(b, ObjectBelief) and (b.protected or a.protected)
                self.cache[key] = 1.0 if (b == "fall" or prot) else 0.3
        return self.cache[key]


def pair_edge(a: ObjectBelief, b: ObjectBelief, horizon: float = HORIZON) -> tuple[float, float]:
    """(tau, d_min): constant relative velocity in the table plane (the objects slide/roll on the table)."""
    r0 = (b.p - a.p)[:2]
    v = (b.v - a.v)[:2]
    R = a.geom.radius_xy() + b.geom.radius_xy()
    vv = float(v @ v)
    if vv < 1e-8:
        return np.inf, float(np.linalg.norm(r0)) - R
    # contact: |r0 + v t| = R
    bq, cq = 2 * float(r0 @ v), float(r0 @ r0) - R * R
    disc = bq * bq - 4 * vv * cq
    if disc >= 0:
        t_hit = (-bq - np.sqrt(disc)) / (2 * vv)
        if 0 <= t_hit <= horizon:
            return float(t_hit), 0.0
        if cq <= 0:                                     # already touching
            return 0.0, 0.0
    t_min = float(np.clip(-(r0 @ v) / vv, 0, horizon))
    return (t_min if t_min > 0 else np.inf), float(np.linalg.norm(r0 + v * t_min)) - R


def risk_graph(belief: SceneBelief, weights: Weights, horizon: float = HORIZON, trained: bool = False) -> Subgraph:
    """trained: the edges' physics from the trained network (graphnet) instead of the constant-velocity formulas."""
    if trained:
        return _trained_graph(belief, weights)
    edges = []
    objs = belief.objects
    for s in belief.supports:
        for o in objs:
            if not s.contains(o.p[:2])[0]:
                continue                                 # not on this support
            tau = s.exit_time(o.p[:2], o.v[:2], horizon)
            if np.isfinite(tau):
                w = weights(o, "fall")
                edges.append(Edge(o.id, s.name, "fall", tau, 0.0, w, w * np.exp(-tau / TAU0)))
    for a_i in range(len(objs)):
        for b_i in range(a_i + 1, len(objs)):
            a, b = objs[a_i], objs[b_i]
            tau, d = pair_edge(a, b, horizon)
            if not np.isfinite(tau):
                continue
            w = max(weights(a, b), weights(b, a))
            rho = w * np.exp(-tau / TAU0) * float(d < D0)
            edges.append(Edge(a.id, b.id, "pair", tau, d, w, rho))
    edges.sort(key=lambda e: -e.rho)
    return _subgraph(edges[:TOP_K])


def _subgraph(top: list[Edge]) -> Subgraph:
    bodies = []
    for e in top:
        for n in (e.i, e.j):
            if e.kind == "pair" or n == e.i:
                if n not in bodies:
                    bodies.append(n)
    return Subgraph(edges=top, r_t=top[0].rho if top else 0.0, bodies=bodies)


def _trained_graph(belief: SceneBelief, weights: Weights) -> Subgraph:
    """rho = w * p, p = the network's P(the edge's two ends interact within T_TRIGGER s if nobody acts): the same
    question the formula above answers with exp(-tau / TAU0) [d_min < D0], learned from rollouts. The subgraph is
    the edges that pass the trigger (at most TOP_K); if none does, the strongest one, for the record."""
    from . import graphnet
    objs, s = belief.objects, belief.supports[0]
    on = [o for o in objs if s.contains(o.p[:2])[0]]     # a body already off the table is not the graph's business
    if not on:
        return Subgraph([], 0.0)
    n = len(on)
    scene = graphnet.from_belief(SceneBelief(belief.stamp, on, belief.supports))
    p, tau = graphnet.Net.load().edges(scene)
    edges = []
    for i, a in enumerate(on):
        w = weights(a, "fall")
        edges.append(Edge(a.id, s.name, "fall", float(tau[i, n]), 0.0, w, w * float(p[i, n])))
        for j in range(i + 1, n):
            b = on[j]
            w = max(weights(a, b), weights(b, a))
            edges.append(Edge(a.id, b.id, "pair", float(tau[i, j]), 0.0, w, w * float(p[i, j])))
    edges.sort(key=lambda e: -e.rho)
    return _subgraph([e for e in edges if e.rho > THETA_R][:TOP_K] or edges[:1])
