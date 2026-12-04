"""The launch ramp (plan §5), as an STL: a 4 deg ramp with a flat-floored channel and side walls with card slots
every SLOT_PITCH; a card in a slot is the release gate (lift it: the object starts from rest at that slot's height).
The plan calibrates each level with dry runs (the overhead camera timing the arrival at the edge), so the slots
are a fine ladder, not precomputed heights: slot k (counted from the exit) starts the object k * 1.4 mm higher.

    python print/ramp.py  -> print/ramp.stl, print/ramp.png
Fits the Voron's 350 mm bed. Prints flat side down, no supports. Tape the exit lip to the table.
"""
import math
import struct
from pathlib import Path

import numpy as np

L = 330.0              # mm, length along the slope's run
SLOPE = 4.0            # deg
LIP = 0.8              # mm, the floor's thickness at the exit
W = 130.0              # mm, channel width (a 67 mm ball, a jar on its side up to ~120 mm long)
WALL_T, WALL_H = 6.0, 18.0
SLOT_W, SLOT_PITCH, SLOT_FIRST = 1.6, 20.0, 40.0
BACK_T = 6.0
HERE = Path(__file__).resolve().parent


def floor(x):
    return LIP + x * math.tan(math.radians(SLOPE))


def prism(profile_xz, y0, y1):
    """Triangles of a prism: a convex polygon in (x, z) extruded from y0 to y1."""
    P = [np.array([x, y0, z]) for x, z in profile_xz]
    Q = [np.array([x, y1, z]) for x, z in profile_xz]
    n, tris = len(P), []
    for i in range(1, n - 1):
        tris += [(P[0], P[i + 1], P[i]), (Q[0], Q[i], Q[i + 1])]
    for i in range(n):
        j = (i + 1) % n
        tris += [(P[i], P[j], Q[j]), (P[i], Q[j], Q[i])]
    return tris


def ramp():
    tris = []
    ext = W / 2 + WALL_T
    tris += prism([(0, 0), (0, LIP), (L, floor(L)), (L, 0)], -ext, ext)           # the floor wedge
    slots = np.arange(SLOT_FIRST, L - BACK_T - 10, SLOT_PITCH)
    edges = [0.0] + [e for s in slots for e in (s - SLOT_W / 2, s + SLOT_W / 2)] + [L - BACK_T]
    for a, b in zip(edges[0::2], edges[1::2]):                                     # wall pieces between slots
        prof = [(a, floor(a)), (a, floor(a) + WALL_H), (b, floor(b) + WALL_H), (b, floor(b))]
        tris += prism(prof, W / 2, ext) + prism(prof, -ext, -W / 2)
    a = L - BACK_T                                                                 # the back wall
    tris += prism([(a, floor(a)), (a, floor(L) + WALL_H), (L, floor(L) + WALL_H), (L, floor(L))], -ext, ext)
    return tris, slots


def write_stl(path, tris):
    with open(path, "wb") as f:
        f.write(b"pglpa ramp".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for a, b, c in tris:
            n = np.cross(b - a, c - a); n = n / (np.linalg.norm(n) + 1e-12)
            f.write(struct.pack("<12fH", *n, *a, *b, *c, 0))


def preview(path, tris):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(8, 4))
    ax = fig.add_subplot(111, projection="3d")
    ax.add_collection3d(Poly3DCollection([np.array(t) for t in tris], facecolor="0.75", edgecolor="0.3", lw=0.1))
    ax.set_xlim(0, L); ax.set_ylim(-L / 2, L / 2); ax.set_zlim(0, 60); ax.view_init(25, -60)
    ax.set_box_aspect((L, L, 60))
    fig.savefig(path, dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    tris, slots = ramp()
    write_stl(HERE / "ramp.stl", tris)
    preview(HERE / "ramp.png", tris)
    print(f"{len(tris)} triangles; {len(slots)} slots; start heights above the exit (mm):",
          [round(floor(s) - LIP, 1) for s in slots])
