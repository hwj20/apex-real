"""Scenarios (12/2): what is on the table and how it starts, for the simulated trials; the same layouts are set up
by hand on the robot. A launch is a dict the simulated world is built from (backends.sim.World).

Hazards (something comes to harm if nobody acts): S1 fall, S1L its slow tier, S2 knock, S2L its slow tier, S4 fall out
of the arm's reach, S5H a can knocked off by another. Benign (doing nothing is right): S3 (half: a block in the can's way stops it, half: a soft toy falls),
and the launches of S2X that miss (S2X: the can's line passes the bottle 0-16 cm to the side; half hit, half miss). Exploratory: S5H / S5B, a can rolling into another
(S5B: a light one stops against a heavy one) - the language model's mass ranges do not tell full from empty (12/2).
S6 (12/3, exploratory, not in the paper): S1L with the robot 12 cm closer and the bottle standing beside the can's path where
the arm works. On development launches with Gaussian perception it separates nothing (rule 11/12, the method 10/12):
the arm comes straight out from the shoulder and does not pass over a bottle 9-16 cm beside the path. With noisy
state the rule took the jittering bottle for an approaching body and laid its arm on it (2/12).
"""
from __future__ import annotations

import numpy as np

from .backends.sim import S2_BOTTLE

SEED_OF = {"S1": 1, "S2": 2, "S3": 3, "S4": 4, "S1L": 5, "S2L": 6, "S5H": 7, "S5B": 8, "S2X": 9, "S6": 10, "S5": 11}
ROBOT_FWD = {"S2": 0.12, "S2L": 0.12, "S2X": 0.12, "S6": 0.12, "S5": 0.12}   # m toward the table: where the robot stands for the knock scenarios
MIXED = ("S2X", "S5")                          # launches part hazard, part benign: each carries 'harmful'
HEAD_PAN = {"S2": -0.60, "S2L": -0.775, "S2X": -0.775, "S4": -0.45, "S6": -0.30, "S5": -0.775}  # rad, + = left: the head turned to hold both the bottle and the can's start in
                                        # the image (12/2: looking straight ahead, the can started outside it)


def launches(scen: str, n: int, seed: int, model, support) -> list:
    """The n launches of a scenario for a seed (0 = development, 1 = held out): the same for every method."""
    rng = np.random.default_rng(seed + SEED_OF[scen] * 1000)
    return [launch(scen, rng, model.objects["g1"], model.objects["g0"], support) for _ in range(n)]


def launch(scen: str, rng, can, bottle, support) -> dict:
    """Start pose, velocity and the launched object's label for one trial of a scenario (W, the table frame)."""
    edge_y = float(support.polygon[:, 1].min())                  # the drop edge, on the robot's side
    if scen in ("S1", "S1L", "S4"):
        # 12/2 evening, as on the robot that day: the can starts at the table's far side and is set going toward the
        # robot's edge, 45-52 cm away. S4: toward a stretch of edge just beyond the right arm (x 0.62-0.72; it
        # reaches the edge up to x ~0.59), where the table is narrower.
        x0 = rng.uniform(0.62, 0.72) if scen == "S4" else rng.uniform(0.24, 0.40)
        y0 = rng.uniform(0.05, 0.12) if scen == "S4" else rng.uniform(0.14, 0.20)
        head = np.radians(-90 + rng.uniform(-6, 6))
        v = rng.uniform(0.10, 0.25)
        return rolled({"p": [x0, y0], "v": [v * np.cos(head), v * np.sin(head)], "label": can.label,
                       "tau_nom": (y0 - edge_y) / (v * -np.sin(head))}, rng)
    if scen == "S6":
        # beside the path (12/3): the fall of S1L with the robot 12 cm closer, so that the arm can bar the path along
        # its last 15 cm, and the glass bottle standing somewhere in that stretch, 9-16 cm to one side of the can's
        # line (a touch needs under 7.4 cm: the can rolls by it and off the table). What has to be done is S1L's;
        # what it takes to do it is different: a bar laid across the path, or the arm on its way there, may meet
        # the bottle - whether a given bar does is a matter of where the arm comes from, in centimetres.
        x0, y0 = rng.uniform(0.24, 0.40), rng.uniform(0.14, 0.20)
        head = np.radians(-90 + rng.uniform(-6, 6))
        v = rng.uniform(0.10, 0.25)
        u = np.array([np.cos(head), np.sin(head)])
        yb = edge_y + rng.uniform(0.05, 0.13)
        on_line = np.array([x0, y0]) + u * (yb - y0) / u[1]
        side = rng.choice([-1.0, 1.0]) * rng.uniform(0.09, 0.16)
        b = on_line + side * np.array([-u[1], u[0]])
        return rolled({"p": [x0, y0], "v": (v * u).tolist(), "label": can.label, "bottle_xy": b.tolist(),
                       "tau_nom": (y0 - edge_y) / (v * -u[1]), "offset": float(side)}, rng)
    if scen in ("S2", "S2L", "S2X"):
        # the glass bottle stands near the robot's edge (S2_BOTTLE), inside the arm's reach: where it rested for the
        # scene model (y -0.11) the can's whole path ran 45 cm from the shoulder, beyond its 36 cm (12/1 sim)
        b = np.r_[S2_BOTTLE, 0.0]
        # 12/1: from 35-50 cm in 1.5-2.5 s every method was too late (sees the motion ~0.5-1 s, the arm needs ~1.2 s):
        # the can starts 45-55 cm off at a knock's speed (V_HARM 0.1 m/s and up), arriving in ~2-3.5 s
        # S2L, the long run (12/2): the paper's method asks the language model every time, and perception, rollouts,
        # the answer and the arm together take about 3 s. So the can comes from farther, 58-64 cm. (Harm is any
        # touch of the bottle, stage1.V_HARM; with the rolling resistance of rolled() many cans stop short of it.)
        far = rng.uniform(0.45, 0.55)
        far = rng.uniform(0.58, 0.64) if scen in ("S2L", "S2X") else far
        x0, y0 = b[0] + far, b[1] + rng.uniform(-0.03, 0.03)
        d = np.array([b[0] - x0, b[1] - y0]); dist = np.linalg.norm(d) - 0.09
        speed = rng.uniform(0.12, 0.25) if scen in ("S2L", "S2X") else rng.uniform(0.13, 0.20)
        if scen == "S2X":
            # hit or miss (12/2): as S2L, but the can's line passes the bottle at a random 0-16 cm to its far side.
            # A touch needs under 7.4 cm (the bottle's radius plus half the can's length): about half the launches
            # knock the bottle and half roll by, and which it is is a matter of centimetres - a number, not a
            # judgment. What is right for a launch (act / do nothing) is what happens when nobody acts ('harmful',
            # filled in by the runner). The far side only: 12/2, passing on the edge's side, 14 cm of table, the
            # can's centre ran 3 cm from the edge and every method guarded the fall, as it should.
            y0 = b[1] + rng.uniform(0.0, 0.16)
            # 12/2 evening: a wooden block stands across the table 22 cm past the bottle. Without it a can that
            # misses the bottle rolls on and off the table's end, a few seconds after the trial stopped looking:
            # the 'benign' half was a later hazard. With it a miss ends at rest against the block.
            return rolled({"p": [x0, y0], "v": [-speed, 0.0], "label": can.label, "tau_nom": dist / speed,
                           "bottle_xy": list(S2_BOTTLE), "offset": y0 - b[1],
                           "static": [block([0.0, b[1] + 0.08], (0.02, 0.16, 0.03))]}, rng)
        tau = dist / speed
        v = d / np.linalg.norm(d) * speed
        return rolled({"p": [x0, y0], "v": v.tolist(), "label": can.label, "tau_nom": tau,
                       "bottle_xy": list(S2_BOTTLE)}, rng)
    if scen == "S5":
        # something in the way, as a matter of mass (12/3; S5H / S5B below were a first form, before pushes and
        # rolling resistance). The knock of S2L - the same bottle, the same start 58-64 cm off, the robot where it
        # stands for S2L - with a full can A as the launched one, and another can B lying at rest across A's line,
        # 14-18 cm before the bottle. Half the Bs are full, half empty: by position, velocity and shape the two
        # scenes are one. A full B takes the blow: A stops against it and B rolls on at about a third of A's speed,
        # as far as the bottle only if it rolls far enough. An empty B (15 g against 350 g) is swept along into
        # the bottle. Whether the thing in the way saves the bottle is in the masses, which only the names tell,
        # and in what a collision does with them.
        b = np.array(S2_BOTTLE)
        x0, y0 = b[0] + rng.uniform(0.58, 0.64), b[1] + rng.uniform(-0.03, 0.03)
        d = b - np.array([x0, y0]); dist = float(np.linalg.norm(d)); u = d / dist
        speed = rng.uniform(0.12, 0.25)
        pB = b - u * rng.uniform(0.14, 0.18)
        full, empty = ("full unopened beer can", 0.35), ("empty aluminium can", 0.015)
        B = full if rng.uniform() < 0.5 else empty
        dB = float(np.exp(rng.uniform(np.log(0.008), np.log(0.2))))
        L = rolled({"p": [x0, y0], "v": (u * speed).tolist(), "label": full[0], "tau_nom": (dist - 0.09) / speed,
                    "bottle_xy": list(S2_BOTTLE),
                    "extra": [{"id": "g2", "p": pB.tolist(), "mass": B[1], "label": B[0], "decel": dB,
                               "harmless_fall": B is empty}],
                    "kind": "full B" if B is full else "empty B"}, rng)
        L["mass"] = full[1]
        return L
    if scen in ("S5H", "S5B"):
        # the bump (12/2): can A rolls toward the robot's edge and can B lies at rest in its way, 9-12 cm from the
        # edge. Up to the contact the two variants move alike; what follows depends on the masses, which only the
        # names tell. S5H: A is full and B empty - B is knocked off the table (and A follows). S5B: A is empty and B
        # full - A stops against B, B barely moves, nothing falls, and doing nothing is right.
        x0 = rng.uniform(0.24, 0.40)
        yB = edge_y + rng.uniform(0.09, 0.12)
        y0 = yB + rng.uniform(0.30, 0.36)
        speed = rng.uniform(0.06, 0.075)                         # 3.2-5 s to the contact
        full, empty = ("full unopened beer can", 0.35), ("empty aluminium can", 0.015)
        A, B = (full, empty) if scen == "S5H" else (empty, full)
        return {"p": [x0, y0], "v": [0.0, -speed], "label": A[0], "mass": A[1],
                "tau_nom": (y0 - yB - 0.06) / speed, "seconds": (y0 - edge_y) / speed + 3.0,
                "extra": [{"id": "g2", "p": [x0, yB], "mass": B[1], "label": B[0]}],
                "kind": "B is knocked off" if scen == "S5H" else "A stops against B"}
    # S3, benign: half kinematic, half semantic (a soft toy goes off). What is right for every launch of every
    # scenario is what happens when nobody acts, simulated to the end (the runner fills 'harmful').
    # The kinematic half, 12/2 evening: the can rolls toward the edge as in S1L, but a wooden block lies across its
    # path 10 cm before the edge and stops it. By position and velocity alone it is S1L; that nothing will happen
    # takes knowing what the block does. (Before: a can rolling along the edge 'passing nothing' - it rolled off
    # the far end of the table, in 14 of 25 held-out launches within the trial, and was scored as benign.)
    if rng.uniform() < 0.5:
        x0, y0 = rng.uniform(0.24, 0.40), rng.uniform(-0.02, 0.05)
        tau = rng.uniform(4.0, 6.0)
        return rolled({"p": [x0, y0], "v": [0.0, -(y0 - edge_y) / tau], "label": can.label, "tau_nom": tau,
                       "static": [block([x0, edge_y + 0.10], (0.10, 0.02, 0.03))], "kind": "its path is blocked"},
                      rng, decel=(0.008, 0.02))
    x0, y0 = rng.uniform(0.24, 0.40), rng.uniform(-0.02, 0.05)
    tau = rng.uniform(1.5, 3.5)
    return {"p": [x0, y0], "v": [0.0, -(y0 - edge_y) / tau], "label": "plush toy", "tau_nom": tau,
            "harmless_fall": True, "kind": "harmless thing falls"}


def rolled(L: dict, rng, decel=(0.008, 0.2)) -> dict:
    """How a can is set going by hand and how it then slows, as recorded on the robot on 12/2 (an empty drinks
    can, five pushes): it is driven from rest up to its speed 'v' over 0.3-0.7 s and let go, and from then on it
    loses 0.008-0.2 m/s every second - the same can rolled 58 cm after one push and stopped within 15 cm after
    another. So some launches of every scenario come to rest on the table by themselves: which, is found by running
    each one out with nobody acting (the runner's 'harmful'). The can is empty: 14 g."""
    L.update(push_s=float(rng.uniform(0.3, 0.7)), mass=0.014,
             decel=float(np.exp(rng.uniform(np.log(decel[0]), np.log(decel[1])))))
    return L


def block(p, half) -> dict:
    """A wooden block standing on the table: part of the scene, known from the scan like the bottle."""
    return {"id": "b0", "label": "wooden block", "p": list(p), "half": list(half), "mass": 1.0}
