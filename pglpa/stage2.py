"""Stage II: constraint-satisfying synthesis (paper Sec. IV-E, Eq. 2).

The chosen Stage I candidate is refined by the cross-entropy method over its continuous parameters theta:
BLOCK theta = the barrier's target point (x, y); PUSH theta = the contact point (x, y) and the push heading. Each
population is rolled out on the same belief samples in one batched call. A sample is feasible if its harm
probability is at most DELTA, every predicate psi_j from the language model holds in every rollout, the arm can
reach it (IK) and it beats the deadline; feasible samples are ranked by the cost c (the time the arm is away from
its task, t_exec), infeasible ones by how far they miss. Anytime: it stops when the remaining margin would drop
below the reserve EPS (or at MAX_S), returning the best feasible sample, else the Stage I candidate.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import skills, stage1
from .sim import rollout
from .timing import now
from .types import Action, Predicate, SceneBelief

DELTA = 0.1            # harm probability allowed (Eq. 2)
EPS = 0.3              # s of margin kept in reserve
MAX_S = 0.3            # s: the plan's Stage II budget
POP, ELITE = 8, 3
STD = {"xy": 0.03, "heading": 0.4}
UPRIGHT_DEG = 30.0
DEFAULT_SPEED_BOUND = 0.3


# ---------------------------------------------------------------- parameters <-> actions
def theta_of(a: Action) -> np.ndarray:
    if a.skill == "BLOCK":
        return np.array(a.params["point"][:2], float)
    d = a.params["direction"]
    return np.array([*a.params["contact"][:2], np.arctan2(d[1], d[0])], float)


def action_of(seed: Action, th: np.ndarray, robot: skills.RobotPose) -> Action:
    if seed.skill == "BLOCK":
        p = [float(th[0]), float(th[1]), seed.params["point"][2]]
        return replace(seed, params={**seed.params, "point": p},
                       t_exec=skills.exec_time(robot, seed.arm, p, seed.params.get("base_dy", 0.0)))
    c = [float(th[0]), float(th[1]), seed.params["contact"][2]]
    return replace(seed, params={**seed.params, "contact": c, "direction": [float(np.cos(th[2])), float(np.sin(th[2])), 0.0]},
                   t_exec=skills.t_move(robot, seed.arm, c))


def std_of(seed: Action) -> np.ndarray:
    return np.array([STD["xy"]] * 2 + ([STD["heading"]] if seed.skill == "PUSH" else []))


# ---------------------------------------------------------------- predicates
def _resolve(belief: SceneBelief, name) -> str | None:
    for o in belief.objects:
        if name in (o.id, o.label):
            return o.id
    return None


def violations(preds: list[Predicate], R: rollout.Rollouts, body: str, belief: SceneBelief) -> int:
    """How many (predicate, rollout) pairs fail; 0 = every psi_j holds in every rollout."""
    bad = 0
    for p in preds:
        o = _resolve(belief, p.args.get("object"))
        if o is None:
            continue                                   # names nothing on the table: nothing to check
        for i, ev in enumerate(R.events):
            if p.kind == "no_contact":
                bad += any(e.kind == "contact" and e.a == o and e.b == body for e in ev)
            elif p.kind == "max_contact_speed":
                bound = float(p.args.get("bound", DEFAULT_SPEED_BOUND))
                bad += any(e.kind == "contact" and e.a == o and e.b == body and e.speed > bound for e in ev)
            elif p.kind == "keep_on_support":
                bad += any(e.kind == "fall" and e.a == o for e in ev)
            elif p.kind == "stay_upright" and o in R.quats:
                q = R.quats[o][i]                       # (T, 4) w, x, y, z: tilt of the body's z axis
                cz = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)
                bad += bool(np.any(cz < np.cos(np.radians(UPRIGHT_DEG))))
    return bad


# ---------------------------------------------------------------- CEM
def synthesize(seed: Action, preds: list[Predicate], belief: SceneBelief, sub, weights, robot: skills.RobotPose,
               tau: float, n: int = stage1.N_SAMPLES, seed_rng: int = 0, t_start: float | None = None,
               max_s: float = MAX_S, late: float | None = None) -> tuple[Action, dict]:
    """-> (the action to execute, a record for stage2.json). t_start: when this decision's clock started (the
    perception stamp's processing start), so the deadline counts the time already spent."""
    t0 = now() if t_start is None else t_start
    rng = np.random.default_rng(seed_rng)
    dyn = [b for b in sub.bodies if any(o.id == b for o in belief.objects)]
    H = min(6.0, (late or tau) + 0.5)           # settled by the latest do-nothing harm (stage1.Screen.late)
    mu, sd = theta_of(seed), std_of(seed)
    best, best_key, iters, last_dt = None, None, [], 0.0
    while True:
        spent = now() - t0
        if iters and (spent + last_dt > max_s or tau - (skills.FRAME_AGE + skills.T_PLAN + spent + last_dt + (best or seed).t_exec) < EPS):
            break
        ti = now()
        TH = mu + rng.normal(size=(POP, len(mu))) * sd
        if not iters:
            TH[0] = mu                                  # the Stage I candidate itself is in the first population
        acts = [action_of(seed, th, robot) for th in TH]
        ok = [skills.feasible(robot, a) for a in acts]
        lag = skills.FRAME_AGE + (now() - t0) + last_dt        # this iteration's answer leaves after it
        bodies = [skills.body_for(robot, a, lag) for a in acts]
        Rs = rollout.run(belief, dyn, n=n, horizon=H, seed=seed_rng, variants=[[b] for b in bodies])
        scored = []
        for a, b, R, reach in zip(acts, bodies, Rs, ok):
            p, _, _ = stage1._p_and_tau(R, weights, belief)
            v = violations(preds, R, b.name, belief)
            margin = tau - (skills.FRAME_AGE + skills.T_PLAN + (now() - t0) + a.t_exec)
            feasible = reach and p <= DELTA and v == 0 and margin > EPS
            # feasible first, by cost; then the infeasible by how far they miss (unreachable worst)
            key = (0, a.t_exec) if feasible else (1, (not reach) * 10 + max(0.0, p - DELTA) + v / n + max(0.0, EPS - margin))
            scored.append((key, a, {"p_harm": p, "violations": v, "reach": reach, "margin": margin,
                                    "feasible": feasible, "t_exec": a.t_exec}))
        scored.sort(key=lambda s: s[0])
        if best_key is None or scored[0][0] < best_key:
            best_key, best, best_info = scored[0][0], scored[0][1], scored[0][2]
        el = np.array([theta_of(a) for _, a, _ in scored[:ELITE]])
        mu, sd = el.mean(0), np.maximum(el.std(0), std_of(seed) * 0.2)
        last_dt = now() - ti
        iters.append({"seconds": last_dt, "best": scored[0][2], "feasible": sum(s[2]["feasible"] for s in scored)})
    found = best_key is not None and best_key[0] == 0
    out = best if found else seed
    return out, {"found": found, "iterations": iters, "best": best_info if best is not None else None,
                 "seed": theta_of(seed).tolist(), "theta": theta_of(out).tolist(), "seconds": now() - t0,
                 "fallback": not found}
