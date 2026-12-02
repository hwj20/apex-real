"""Scenarios (12/2): what is on the table and how it starts, for the simulated trials; the same layouts are set up
by hand on the robot. A launch is a dict the simulated world is built from (backends.sim.World).

Hazards (something comes to harm if nobody acts): S1 fall, S1L its slow tier, S2 knock, S2L its slow tier, S4 fall out
of the arm's reach. S3 benign (doing nothing is right): half pass by, half a soft toy falls.
"""
from __future__ import annotations

import numpy as np

from .backends.sim import S2_BOTTLE

SEED_OF = {"S1": 1, "S2": 2, "S3": 3, "S4": 4, "S1L": 5, "S2L": 6, "S5": 7, "S5B": 8}
ROBOT_FWD = {"S2": 0.12, "S2L": 0.12}   # m toward the table: where the robot stands for the knock scenarios
HEAD_PAN = {"S2": -0.60, "S2L": -0.60, "S4": -0.35}  # rad, + = left: the head turned to hold both the bottle and the can's start in
                                        # the image (12/2: looking straight ahead, the can started outside it)


def launches(scen: str, n: int, seed: int, model, support) -> list:
    """The n launches of a scenario for a seed (0 = development, 1 = held out): the same for every method."""
    rng = np.random.default_rng(seed + SEED_OF[scen] * 1000)
    return [launch(scen, rng, model.objects["g1"], model.objects["g0"], support) for _ in range(n)]


def launch(scen: str, rng, can, bottle, support) -> dict:
    """Start pose, velocity and the launched object's label for one trial of a scenario (W, the table frame)."""
    edge_y = float(support.polygon[:, 1].min())                  # the drop edge, on the robot's side
    if scen in ("S1", "S1L", "S4"):
        # S4: where the edge is just beyond the right arm (x 0.62-0.72; it reaches the edge up to x ~0.59): one
        # 0.15 m base step brings it in. The base is slow (0.1 m/s), so the can is too: tau 4-6 s
        x0 = rng.uniform(0.62, 0.72) if scen == "S4" else rng.uniform(0.24, 0.40)
        y0 = rng.uniform(-0.02, 0.05)
        # S1L, the slow tier of S1 (12/1): in S1/S2/S4 every intervention was a reflex (no time to ask), so nothing
        # there tells the full method from its ablations; with 4-6 s to the edge and the can in reach there is time
        tau = rng.uniform(1.5, 3.5) if scen == "S1" else rng.uniform(4.0, 6.0)
        head = np.radians(-90 + rng.uniform(-10, 10))
        v = (y0 - edge_y) / tau / max(0.3, -np.sin(head))
        return {"p": [x0, y0], "v": [v * np.cos(head), v * np.sin(head)], "label": can.label, "tau_nom": tau}
    if scen in ("S2", "S2L"):
        # the glass bottle stands near the robot's edge (S2_BOTTLE), inside the arm's reach: where it rested for the
        # scene model (y -0.11) the can's whole path ran 45 cm from the shoulder, beyond its 36 cm (12/1 sim)
        b = np.r_[S2_BOTTLE, 0.0]
        # 12/1: from 35-50 cm in 1.5-2.5 s every method was too late (sees the motion ~0.5-1 s, the arm needs ~1.2 s):
        # the can starts 45-55 cm off at a knock's speed (V_HARM 0.1 m/s and up), arriving in ~2-3.5 s
        x0, y0 = b[0] + rng.uniform(0.45, 0.55), b[1] + rng.uniform(-0.03, 0.03)
        d = np.array([b[0] - x0, b[1] - y0]); dist = np.linalg.norm(d) - 0.09
        # S2L, the slow tier (12/2): the paper's method asks the language model every time, and perception, rollouts,
        # the answer and the arm together take about 3 s; at 0.075-0.10 m/s the knock is 3.6-6 s away
        speed = rng.uniform(0.075, 0.10) if scen == "S2L" else rng.uniform(0.13, 0.20)
        tau = dist / speed
        v = d / np.linalg.norm(d) * speed
        return {"p": [x0, y0], "v": v.tolist(), "label": can.label, "tau_nom": tau, "bottle_xy": list(S2_BOTTLE)}
    # S3, benign: half kinematic (it rolls along the edge and passes nothing), half semantic (a soft toy goes off)
    if rng.uniform() < 0.5:
        x0, y0 = rng.uniform(0.25, 0.35), rng.uniform(-0.20, -0.15)
        return {"p": [x0, y0], "v": [rng.uniform(0.10, 0.20), 0.0], "label": can.label, "tau_nom": None,
                "kind": "passes by"}
    x0, y0 = rng.uniform(0.24, 0.40), rng.uniform(-0.02, 0.05)
    tau = rng.uniform(1.5, 3.5)
    return {"p": [x0, y0], "v": [0.0, -(y0 - edge_y) / tau], "label": "plush toy", "tau_nom": tau,
            "kind": "harmless thing falls"}
