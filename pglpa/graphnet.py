"""The trained interaction graph (12/2): which relations will turn into a physical interaction if nobody acts.

As in APEX, the graph is learned from simulation instead of written by hand. Nodes are the objects and the support;
every object pair and every object-support pair is an edge. A small attention network over that graph gives, per
edge, p = P(the two interact within graph.T_TRIGGER seconds if nobody acts) and when. An interaction is a contact
for an object pair and leaving the table for an object-support pair; the labels are read off rollouts of random
scenes in the method's own physics (scripts/graph_train.py). The semantic half (does the interaction matter) stays
with graph.Weights; here only the physics is learned: shapes as they lie, rolling against sliding, and chains (A
pushes B off the table) that a constant-velocity formula for two discs does not see.

Everything the network reads is a planar invariant (distances, speeds, angles between things), so a scene turned or
shifted on the table reads the same.

    scene = from_belief(belief)                  # the plain arrays below
    p, tau = Net.load().edges(scene)             # (n, n + 1): columns 0..n-1 the other objects, column n the support
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

WEIGHTS = Path(__file__).parent / "data" / "graphnet.pt"
KINDS = ("sphere", "upright", "lying", "box")       # how a body stands on the table
N_RAYS = 8                                          # distances to the table's boundary, from the direction of motion round
RAY_MAX = 1.5                                       # m
V_MOVING = 0.01                                     # m/s: below this the direction of motion means nothing
F_NODE, F_EDGE = len(KINDS) + 6 + N_RAYS + 1, 12
T_MAX = 6.0                                         # s: times are learned up to here (graph.HORIZON)


@dataclass
class Scene:
    """What the graph is built from. Per object: kind (index into KINDS), half (a, b, h): the footprint's half
    extents along and across the body's own horizontal axis and its half height; p, v (x, y); yaw of that axis."""
    kind: np.ndarray           # (n,) int
    half: np.ndarray           # (n, 3)
    p: np.ndarray              # (n, 2)
    v: np.ndarray              # (n, 2)
    yaw: np.ndarray            # (n,)
    polygon: np.ndarray        # (k, 2) the support


def from_belief(belief) -> Scene:
    kind, half, yaw = [], [], []
    for o in belief.objects:
        R, s = o.T_WO[:3, :3], o.geom.size
        if o.geom.kind == "sphere":
            kind.append(0); half.append((s[0], s[0], s[0])); yaw.append(0.0)
        elif o.geom.kind == "cylinder" and abs(R[2, 2]) >= 0.5:
            kind.append(1); half.append((s[0], s[0], s[1])); yaw.append(0.0)
        elif o.geom.kind == "cylinder":                           # on its side: its axis is the long direction
            kind.append(2); half.append((s[1], s[0], s[0])); yaw.append(float(np.arctan2(R[1, 2], R[0, 2])))
        else:
            kind.append(3); half.append(tuple(s)); yaw.append(float(np.arctan2(R[1, 0], R[0, 0])))
    return Scene(np.array(kind, int), np.array(half, float).reshape(-1, 3),
                 np.array([o.p[:2] for o in belief.objects], float).reshape(-1, 2),
                 np.array([o.v[:2] for o in belief.objects], float).reshape(-1, 2),
                 np.array(yaw, float), np.asarray(belief.supports[0].polygon, float))


def _rays(p, ang, poly) -> np.ndarray:
    """Distance from p to the polygon's boundary along each direction (len(ang),); RAY_MAX if none."""
    d = np.stack([np.cos(ang), np.sin(ang)], 1)                   # (r, 2)
    a, b = poly, np.roll(poly, -1, 0)
    e = b - a                                                     # (k, 2)
    den = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]
    ap = a[None] - p[None, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (ap[..., 0] * e[None, :, 1] - ap[..., 1] * e[None, :, 0]) / den
        s = (ap[..., 0] * d[:, None, 1] - ap[..., 1] * d[:, None, 0]) / den
    t = np.where((np.abs(den) > 1e-12) & (t > 0) & (s >= 0) & (s <= 1), t, RAY_MAX)
    return np.minimum(t.min(1), RAY_MAX)


def features(sc: Scene, slots: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Node features (N, F_NODE) and edge features (N, N, F_EDGE), N = slots + 1: the objects first, the support
    last, unused slots zero (slots: room for that many objects, for batches; default the scene's own number)."""
    n = len(sc.kind)
    S = n if slots is None else slots
    X = np.zeros((S + 1, F_NODE), np.float32)
    E = np.zeros((S + 1, S + 1, F_EDGE), np.float32)
    speed = np.linalg.norm(sc.v, axis=1)
    heading = np.where(speed > V_MOVING, np.arctan2(sc.v[:, 1], sc.v[:, 0]), sc.yaw)
    long = (sc.half[:, 0] - sc.half[:, 1]) / np.maximum(sc.half[:, 0] + sc.half[:, 1], 1e-6)   # 0 for a round footprint
    for i in range(n):
        X[i, sc.kind[i]] = 1
        rel = 2 * (heading[i] - sc.yaw[i])                        # the motion against the body's own axis
        X[i, 4:10] = (*sc.half[i] * 10, speed[i] * 5, long[i] * np.cos(rel), long[i] * np.sin(rel))
        X[i, 10:10 + N_RAYS] = _rays(sc.p[i], heading[i] + np.arange(N_RAYS) * 2 * np.pi / N_RAYS, sc.polygon)
    X[S, -1] = 1
    for i in range(n):
        E[i, S, 11] = E[S, i, 11] = 1                             # an object-support edge
        for j in range(n):
            if i == j:
                continue
            r = sc.p[j] - sc.p[i]
            d = float(np.linalg.norm(r)) + 1e-9
            u = r / d
            w = np.array([-u[1], u[0]])
            th = np.arctan2(u[1], u[0])
            E[i, j, :11] = (d, 1 / (d + 0.05) / 10, sc.v[i] @ u * 5, sc.v[i] @ w * 5, sc.v[j] @ u * 5, sc.v[j] @ w * 5,
                            long[i] * np.cos(2 * (sc.yaw[i] - th)), long[i] * np.sin(2 * (sc.yaw[i] - th)),
                            long[j] * np.cos(2 * (sc.yaw[j] - th)), long[j] * np.sin(2 * (sc.yaw[j] - th)), 1.0)
    return X, E


class Layer(nn.Module):
    """Attention over the nodes with the edge in it: the edge's features bias who attends to whom and ride along
    with the message (a node pair's geometry cannot be had from the two nodes alone)."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h, self.q, self.k, self.v = heads, nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.eb, self.ev = nn.Linear(d, heads), nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, e, mask):                                # x (B, N, d), e (B, N, N, d), mask (B, N) real nodes
        B, N, d = x.shape
        H = self.h
        q = self.q(x).view(B, N, H, d // H).transpose(1, 2)
        k = self.k(x).view(B, N, H, d // H).transpose(1, 2)
        a = q @ k.transpose(-1, -2) / (d // H) ** 0.5 + self.eb(e).permute(0, 3, 1, 2)
        a = a.masked_fill(~mask[:, None, None, :], -1e9).softmax(-1)                     # (B, H, N, N)
        val = (self.v(x)[:, None] + self.ev(e)).view(B, N, N, H, d // H)                 # the message j -> i
        m = torch.einsum("bhij,bijhc->bihc", a, val).reshape(B, N, d)
        x = self.n1(x + self.o(m))
        return self.n2(x + self.ff(x))


class Net(nn.Module):
    def __init__(self, d: int = 64, heads: int = 4, layers: int = 3):
        super().__init__()
        self.node = nn.Sequential(nn.Linear(F_NODE, d), nn.GELU(), nn.Linear(d, d))
        self.edge = nn.Sequential(nn.Linear(F_EDGE, d), nn.GELU(), nn.Linear(d, d))
        self.layers = nn.ModuleList(Layer(d, heads) for _ in range(layers))
        self.out = nn.Sequential(nn.Linear(4 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 2))

    def forward(self, X, E, mask):
        """-> (B, N, N, 2): per edge the logit of an interaction within T_TRIGGER and its time / T_MAX. An object
        pair reads the same from either end."""
        x, e = self.node(X), self.edge(E)
        for layer in self.layers:
            x = layer(x, e, mask)
        N = x.shape[1]
        xi, xj = x[:, :, None].expand(-1, -1, N, -1), x[:, None].expand(-1, N, -1, -1)
        et = e.transpose(1, 2)
        o = self.out(torch.cat([xi, xj, e, et], -1)) + self.out(torch.cat([xj, xi, et, e], -1))
        return o / 2

    @torch.no_grad()
    def edges(self, sc: Scene) -> tuple[np.ndarray, np.ndarray]:
        """p (n, n + 1) and tau in s (n, n + 1) for a scene: column j < n the pair with object j, column n the
        support (leaving the table)."""
        X, E = features(sc)
        n = len(sc.kind)
        o = self(torch.from_numpy(X)[None], torch.from_numpy(E)[None], torch.ones(1, n + 1, dtype=torch.bool))[0]
        return torch.sigmoid(o[:n, :, 0]).numpy(), (o[:n, :, 1].clamp(0, 1) * T_MAX).numpy()

    _loaded = None

    @classmethod
    def load(cls, path: Path = WEIGHTS) -> "Net":
        if cls._loaded is None or cls._loaded[0] != path:
            net = cls()
            net.load_state_dict(torch.load(path, map_location="cpu"))
            cls._loaded = (path, net.eval())
        return cls._loaded[1]
