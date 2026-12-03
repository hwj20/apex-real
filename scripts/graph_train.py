"""Train the interaction graph (pglpa/graphnet.py) on random scenes rolled out in the method's own physics (12/2).

    PYTHONPATH=. $PY scripts/graph_train.py data --n 150000 --out ~/pglpa_trials/graph_data/train.npz --seed 0
    PYTHONPATH=. $PY scripts/graph_train.py data --n 20000  --out ~/pglpa_trials/graph_data/test.npz  --seed 1
    PYTHONPATH=. $PY scripts/graph_train.py fit  --train .../train.npz --test .../test.npz     -> pglpa/data/graphnet.pt

A scene: a table of random size, 1-4 bodies of random shape and size lying or standing on it, some of them moving
(aimed at another body with a random miss, at the table's edge, or anywhere; round things more often than flat ones). It is rolled out for 6 s with nobody
acting; the label of an edge is when its two ends first interact (an object pair: contact; an object and the table:
the object leaves it). The network sees the scene as perception would give it (noise on positions and velocities).
The same scenes are also scored with the hand-written graph (constant velocity, two discs) for comparison.
"""
from __future__ import annotations

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pglpa import graph, graphnet
from pglpa.sim import rollout
from pglpa.types import CollisionProxy, ObjectBelief, SceneBelief, SupportSurface

SLOTS = 4                       # objects per scene at most
P_NOISE, V_NOISE = 0.004, 0.015  # m, m/s (1 sigma per axis): what the tracker's estimates carry


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def random_scene(rng) -> SceneBelief:
    W, H = rng.uniform(0.6, 1.3), rng.uniform(0.4, 0.8)
    o = rng.uniform(-0.2, 0.2, 2)
    poly = np.array([[0, 0], [W, 0], [W, H], [0, H]]) + o
    n = int(rng.choice([1, 2, 3, 4], p=[0.2, 0.4, 0.25, 0.15]))
    specs = []
    while len(specs) < n:
        kind = rng.choice(["sphere", "upright", "lying", "box"], p=[0.1, 0.3, 0.35, 0.25])
        if kind == "sphere":
            r = rng.uniform(0.02, 0.045); geom, bound, z = CollisionProxy("sphere", (r,)), r, r
        elif kind == "upright":
            r, hh = rng.uniform(0.02, 0.05), rng.uniform(0.03, 0.12)
            geom, bound, z = CollisionProxy("cylinder", (r, hh)), r, hh
        elif kind == "lying":
            r, hl = rng.uniform(0.025, 0.045), rng.uniform(0.04, 0.09)
            geom, bound, z = CollisionProxy("cylinder", (r, hl)), float(np.hypot(r, hl)), r
        else:
            hx, hy, hz = rng.uniform(0.02, 0.07), rng.uniform(0.02, 0.07), rng.uniform(0.01, 0.05)
            geom, bound, z = CollisionProxy("box", (hx, hy, hz)), float(np.hypot(hx, hy)), hz
        p = o + rng.uniform([bound, bound], [W - bound, H - bound])
        if any(np.linalg.norm(p - q["p"]) < bound + q["bound"] + 0.01 for q in specs):
            continue
        specs.append(dict(kind=kind, geom=geom, bound=bound, z=z, p=p, yaw=rng.uniform(-np.pi, np.pi), v=np.zeros(2)))
    for k, s in enumerate(specs):
        if rng.random() > (0.6 if s["kind"] in ("lying", "sphere") else 0.25):   # what travels on a table rolls;
            continue                                                            # a pushed box stops within centimetres
        u = rng.random()
        others = [q for q in specs if q is not s]
        if u < 0.5 and others:                                    # at another body, with a miss
            t = others[rng.integers(len(others))]["p"] - s["p"]
            d = t / (np.linalg.norm(t) + 1e-9)
            d = t + np.array([-d[1], d[0]]) * rng.normal(0, 0.07)
        elif u < 0.8:                                             # at a point of the table's edge
            e = rng.integers(4); a, b = poly[e], poly[(e + 1) % 4]
            d = a + (b - a) * rng.random() - s["p"]
        else:
            d = rng.normal(0, 1, 2)
        s["v"] = d / (np.linalg.norm(d) + 1e-9) * rng.uniform(0.03, 0.35)
        if s["kind"] == "lying" and rng.random() < 0.8:           # it rolls: its axis across the motion
            s["yaw"] = np.arctan2(s["v"][1], s["v"][0]) + np.pi / 2
    objs = []
    for k, s in enumerate(specs):
        T = np.eye(4)
        T[:3, :3] = _rot_z(s["yaw"]) @ (np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]]) if s["kind"] == "lying" else np.eye(3))
        T[:3, 3] = (*s["p"], s["z"])
        m, mu = rng.uniform(0.02, 0.5), rng.uniform(0.3, 0.8)
        objs.append(ObjectBelief(f"o{k}", s["kind"], T, np.array([*s["v"], 0, 0, 0, 0.0]), np.zeros((12, 12)), s["geom"],
                                 mass_range=(m, m), friction_range=(mu, mu)))
    return SceneBelief(0.0, objs, [SupportSurface("table", poly)])


def one(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    b = random_scene(rng)
    n = len(b.objects)
    R = rollout.run(b, [o.id for o in b.objects], n=1, horizon=graphnet.T_MAX)
    t = np.full((SLOTS, SLOTS + 1), np.inf, np.float32)           # [i, j] pair, [i, SLOTS] leaving the table
    idx = {o.id: k for k, o in enumerate(b.objects)}
    for e in R.events[0]:
        i = idx[e.a]
        j = SLOTS if e.kind == "fall" else idx[e.b]
        t[i, j] = min(t[i, j], e.t)
        if j < SLOTS:
            t[j, i] = t[i, j]
    # what perception hands over: the same scene with noise on where things are and how fast they move
    if rng.random() < 0.8:
        for o in b.objects:
            o.T_WO[:2, 3] += rng.normal(0, P_NOISE, 2)
            o.twist_W[:2] += rng.normal(0, V_NOISE, 2)
    X, E = graphnet.features(graphnet.from_belief(b), SLOTS)
    hand = np.full((SLOTS, SLOTS + 1), np.inf, np.float32)        # the hand-written graph's time for the same edge
    s = b.supports[0]
    for i, o in enumerate(b.objects):
        if s.contains(o.p[:2])[0]:
            hand[i, SLOTS] = s.exit_time(o.p[:2], o.v[:2], graph.HORIZON)
        for j, o2 in enumerate(b.objects):
            if j > i:
                tau, d = graph.pair_edge(o, o2)
                hand[i, j] = hand[j, i] = tau if d < graph.D0 else np.inf
    return dict(X=X, E=E, t=t, hand=hand, n=n)


def make_data(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    seeds = [a.seed * 10_000_000 + k for k in range(a.n)]
    with Pool(a.procs) as pool:
        rows = pool.map(one, seeds, chunksize=200)
    out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    Path(a.out).expanduser().parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(a.out).expanduser(), **out)
    valid = _valid(out["n"])
    pos = (out["t"] <= graph.T_TRIGGER) & valid
    print(f"{a.n} scenes, {valid.sum()} edges, {pos.sum()} interact within {graph.T_TRIGGER} s "
          f"(pairs {pos[:, :, :SLOTS].sum()}, leaving the table {pos[:, :, SLOTS].sum()})")


def _valid(n) -> np.ndarray:
    """(S, SLOTS, SLOTS + 1): the edges that exist (each object pair once, each object with the support)."""
    i = np.arange(SLOTS)[None, :, None]
    j = np.arange(SLOTS + 1)[None, None, :]
    nn_ = n[:, None, None]
    return (i < nn_) & (((j < nn_) & (j > i)) | (j == SLOTS))


def _auc(score, y) -> float:
    order = np.argsort(score)
    r = np.empty(len(score)); r[order] = np.arange(1, len(score) + 1)
    npos = y.sum()
    return float((r[y].sum() - npos * (npos + 1) / 2) / max(1, npos * (len(y) - npos)))


def report(name, p, t_pred, D):
    valid = _valid(D["n"])
    y = (D["t"] <= graph.T_TRIGGER)
    out = []
    for kind, sl in (("pair", np.s_[:, :, :SLOTS]), ("leaving the table", np.s_[:, :, SLOTS])):
        v, yy, pp = valid[sl], y[sl], p[sl]
        acc = ((pp[v] > 0.5) == yy[v]).mean()
        tp, fp, fn = (pp[v] > 0.5) & yy[v], (pp[v] > 0.5) & ~yy[v], (pp[v] <= 0.5) & yy[v]
        s = f"{kind}: accuracy {acc:.3f}, AUC {_auc(pp[v], yy[v]):.3f}, missed {fn.sum()}/{yy[v].sum()}, false {fp.sum()}/{(~yy[v]).sum()}"
        if t_pred is not None:
            both = v & yy & (pp > 0.5)
            s += f", time error (median) {np.median(np.abs(t_pred[sl][both] - D['t'][sl][both])):.2f} s"
        out.append(s)
    print(f"  {name:12s} " + "\n               ".join(out))


def fit(a):
    import torch
    torch.manual_seed(0)
    tr, te = (dict(np.load(Path(p).expanduser())) for p in (a.train, a.test))
    net = graphnet.Net()
    print(sum(p.numel() for p in net.parameters()), "parameters;", len(tr["n"]), "training scenes")
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    steps = a.epochs * (len(tr["n"]) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)

    def tensors(D, idx):
        X, E, t, n = (torch.from_numpy(D[k][idx]) for k in ("X", "E", "t", "n"))
        mask = torch.arange(SLOTS + 1)[None] < n[:, None]
        mask[:, SLOTS] = True
        return X, E, t, mask, torch.from_numpy(_valid(D["n"][idx]))

    def forward(D, idx):
        X, E, t, mask, valid = tensors(D, idx)
        o = net(X, E, mask)[:, :SLOTS]                            # (B, SLOTS, SLOTS + 1, 2)
        return o, t, valid

    rng = np.random.default_rng(0)
    for ep in range(a.epochs):
        net.train()
        perm, tot = rng.permutation(len(tr["n"])), 0.0
        for k in range(len(perm) // a.batch):
            o, t, valid = forward(tr, np.sort(perm[k * a.batch:(k + 1) * a.batch]))
            y = (t <= graph.T_TRIGGER).float()
            timed = valid & (t <= graphnet.T_MAX)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(o[..., 0][valid], y[valid]) \
                + torch.nn.functional.smooth_l1_loss(o[..., 1][timed], t[timed] / graphnet.T_MAX, beta=0.05) * 5
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        print(f"epoch {ep + 1}: loss {tot / (len(perm) // a.batch):.4f}", flush=True)
    net.eval()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), a.out)
    print("saved", a.out)
    with torch.no_grad():
        outs = [forward(te, np.arange(k, min(k + 4096, len(te["n"]))))[0] for k in range(0, len(te["n"]), 4096)]
        o = torch.cat(outs)
    p, t_pred = torch.sigmoid(o[..., 0]).numpy(), (o[..., 1].clamp(0, 1) * graphnet.T_MAX).numpy()
    print(f"held-out scenes ({len(te['n'])}): will the edge's two ends interact within {graph.T_TRIGGER} s?")
    report("trained", p, t_pred, te)
    report("hand-written", (te["hand"] <= graph.T_TRIGGER).astype(float), np.where(np.isfinite(te["hand"]), te["hand"], 0), te)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--n", type=int, default=150000); d.add_argument("--seed", type=int, default=0)
    d.add_argument("--out", required=True); d.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    f = sub.add_parser("fit")
    f.add_argument("--train", required=True); f.add_argument("--test", required=True)
    f.add_argument("--epochs", type=int, default=30); f.add_argument("--batch", type=int, default=512)
    f.add_argument("--out", default=str(graphnet.WEIGHTS))
    a = ap.parse_args()
    make_data(a) if a.cmd == "data" else fit(a)
