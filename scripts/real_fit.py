"""What moved the empty can recorded on 12/2? (12/2 night)

    python scripts/real_fit.py [--tracks ~/pglpa_trials/tracks_1202] [--out ~/pglpa_trials/fit_1202]

Three of the stick pushes end on the table, and in each the can stops, rolls BACK 3-6 cm and rocks before it
settles. No rolling resistance does that: the can is out of balance (its centre of mass is off its axis) and rocks
about the low point like a pendulum. The model, for the distance s rolled since release:

    s'' = -a_r sign(s') - c s' - A sin(s / r + phi)

a_r: dry rolling resistance, c: viscous loss, A: the imbalance (A = g e / 2r for a thin shell with its centre of mass
e off the axis); one (a_r, c, A) for the can, a release speed and a phase for each push. Fitted to the tracks of
scripts/real_tracks.py (the ground-truth camera, 30 fps) from the release to the end of the recording. Also, for
comparison, what the rollouts assume: one constant deceleration, fitted to the same roll up to its first stop.
Writes fit.json and fit.pdf / fit.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--tracks", type=Path, default=Path.home() / "pglpa_trials" / "tracks_1202")
ap.add_argument("--out", type=Path, default=Path.home() / "pglpa_trials" / "fit_1202")
ap.add_argument("--restarts", type=int, default=16)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
R_CAN = 0.033
# the stretch of each recording after the stick has left the can (read off the tracks; s of the recording's clock)
ROLLS = {"trial_1202_191327": (7.9, 15.5), "trial_1202_191643": (9.0, 15.0), "trial_1202_192008": (9.3, 15.5)}


def smooth(x, k=5):
    return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")


def roll(v0, phi, a_r, c, A, T, dt=0.004):
    n = int(T[-1] / dt) + 2
    s, v, out = 0.0, v0, np.empty(n)
    for i in range(n):
        out[i] = s
        g = -A * np.sin(s / R_CAN + phi) - c * v
        if abs(v) < 1e-4 and abs(g) <= a_r:
            v = 0.0
            continue
        v2 = v + (g - a_r * (np.sign(v) if abs(v) >= 1e-4 else np.sign(g))) * dt
        if v != 0 and v2 * v < 0 and abs(g) <= a_r:
            v2 = 0.0
        s += 0.5 * (v + v2) * dt
        v = v2
    return np.interp(T, np.arange(n) * dt, out)


def nelder_mead(f, x0, step, iters=1500):
    n = len(x0)
    X = [np.array(x0, float)] + [np.array(x0, float) + np.eye(n)[i] * step[i] for i in range(n)]
    F = [f(x) for x in X]
    for _ in range(iters):
        o = np.argsort(F); X = [X[i] for i in o]; F = [F[i] for i in o]
        if F[-1] - F[0] < 1e-12:
            break
        c = np.mean(X[:-1], axis=0); xr = c + (c - X[-1]); fr = f(xr)
        if fr < F[0]:
            xe = c + 2 * (c - X[-1]); fe = f(xe)
            X[-1], F[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < F[-2]:
            X[-1], F[-1] = xr, fr
        else:
            xc = c + 0.5 * (X[-1] - c); fc = f(xc)
            if fc < F[-1]:
                X[-1], F[-1] = xc, fc
            else:
                X = [X[0]] + [X[0] + 0.5 * (x - X[0]) for x in X[1:]]; F = [F[0]] + [f(x) for x in X[1:]]
    i = int(np.argmin(F))
    return X[i], F[i]


D = []
for name, (t0, t1) in ROLLS.items():
    Z = np.load(a.tracks / f"{name}.npz")
    t, y = Z["t"], smooth(Z["y"])                    # the cans were pushed along -y; x is the blob's jitter
    m = (t >= t0) & (t <= t1)
    D.append((name, t[m] - t[m][0], -(y[m] - y[m][0])))


def cost(p):
    if min(p[0], p[1], p[2]) < 0 or any(p[3 + 2 * i] < 0 for i in range(len(D))):
        return 1e9
    return float(np.mean(np.concatenate([roll(p[3 + 2 * i], p[4 + 2 * i], p[0], p[1], p[2], T) - S
                                         for i, (_, T, S) in enumerate(D)]) ** 2))


rng = np.random.default_rng(0)
best = (None, 1e18)
for k in range(a.restarts):
    p0, st = [rng.uniform(0.002, 0.04), rng.uniform(0.1, 1.5), rng.uniform(0.08, 0.45)], [0.01, 0.2, 0.05]
    for _, T, S in D:
        p0 += [max((S[5] - S[0]) / (T[5] - T[0]), 0.05), rng.uniform(0, 2 * np.pi)]; st += [0.05, 0.6]
    x, fx = nelder_mead(cost, p0, st)
    if fx < best[1]:
        best = (x, fx)
p = best[0]
out = {"a_r": float(p[0]), "c": float(p[1]), "A": float(p[2]), "com_offset_mm": float(p[2] * 2 * R_CAN / 9.81 * 1000),
       "rolls": []}
print(f"the can: dry rolling resistance {p[0]:.3f} m/s^2, viscous loss {p[1]:.2f} 1/s, imbalance {p[2]:.3f} m/s^2 "
      f"(centre of mass about {out['com_offset_mm']:.1f} mm off the axis)")
curves = []
for i, (name, T, S) in enumerate(D):
    M = roll(p[3 + 2 * i], p[4 + 2 * i], p[0], p[1], p[2], T)
    k = int(np.argmax(S))                            # up to the first stop: what one constant deceleration can fit
    c2 = np.polyfit(T[:k + 1], S[:k + 1], 2)
    rec = {"trial": name, "v0": float(p[3 + 2 * i]), "seconds": float(T[-1]),
           "rms_mm": float(np.sqrt(np.mean((M - S) ** 2)) * 1000), "furthest_cm": float(S.max() * 100),
           "end_cm": float(S[-5:].mean() * 100), "rolled_back_cm": float((S.max() - S[k:].min()) * 100),
           "model_furthest_cm": float(M.max() * 100), "model_end_cm": float(M[-5:].mean() * 100),
           "const_decel": float(-2 * c2[0]),
           "const_decel_rms_mm": float(np.sqrt(np.mean((np.polyval(c2, T[:k + 1]) - S[:k + 1]) ** 2)) * 1000)}
    out["rolls"].append(rec)
    curves.append((T, S, M, T[:k + 1], np.polyval(c2, T[:k + 1])))
    print(f"{name}: released at {rec['v0']:.2f} m/s; furthest {rec['furthest_cm']:.1f} cm (model "
          f"{rec['model_furthest_cm']:.1f}), rolled back {rec['rolled_back_cm']:.1f} cm, came to rest at "
          f"{rec['end_cm']:.1f} cm (model {rec['model_end_cm']:.1f}); rms {rec['rms_mm']:.1f} mm over "
          f"{rec['seconds']:.1f} s | one constant deceleration up to the first stop: {rec['const_decel']:.3f} m/s^2, "
          f"rms {rec['const_decel_rms_mm']:.1f} mm, and it stays there")
(a.out / "fit.json").write_text(json.dumps(out, indent=1))

import matplotlib                                                           # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                             # noqa: E402
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, axs = plt.subplots(1, len(curves), figsize=(7.0, 1.9), sharey=True)
for i, (ax, (T, S, M, Tc, Sc)) in enumerate(zip(axs, curves)):
    ax.plot(T, S * 100, ".", ms=1.8, color="0.6", label="recorded")
    ax.plot(Tc, Sc * 100, "--", lw=0.8, color="k", label="constant deceleration")
    ax.plot([Tc[-1], T[-1]], [Sc[-1] * 100] * 2, "--", lw=0.8, color="k")
    ax.plot(T, M * 100, "-", lw=1.0, color="k", label="unbalanced roller")
    ax.set_xlabel("time since release (s)")
    ax.set_title(f"push {i + 3}", fontsize=8, pad=2)
    ax.tick_params(direction="in", width=0.6, length=2.5, top=True, right=True)
axs[0].set_ylabel("distance rolled (cm)")
axs[-1].legend(frameon=False, loc="lower right", handlelength=1.8, fontsize=7)
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(a.out / "fit.pdf"); fig.savefig(a.out / "fit.png", dpi=250)
print("->", a.out / "fit.pdf")
