"""Paper figure (12/1): success against the nominal time to the edge, from the closed-loop simulation's S1 and S1-slow
trials (the same 60 launches for every method). Academic style: flat, black frame, serif text; markers and line styles
back the colours (palette checked with the dataviz validator: all pass, light surface).

    $PY scripts/fig_sim_deadline.py [out.pdf]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

T = Path.home() / "pglpa_trials"
BINS = [(1.5, 2.5), (2.5, 3.5), (4.0, 5.0), (5.0, 6.0)]
BIG = ("sim_1201_big_main",)
NOREFLEX = ("sim_1201_big_noreflex",) if (T / "sim_1201_big_noreflex" / "trials.jsonl").exists() \
    else ("sim_1201_final_abl", "sim_1201_final_s1l")            # the 30-launch run until the 100-launch one is in
SERIES = [  # label, method, files, colour, marker, line style
    ("PGLPA (full)", "pglpa_full", BIG, "#0072B2", "o", "-"),
    ("Mean-state rollout ($N{=}1$)", "n1", BIG, "#AA4499", "D", "-."),
    ("Reactive-TTC", "reactive_ttc", BIG, "#D55E00", "s", "--"),
    ("No reflex path", "no_reflex", NOREFLEX, "#009E73", "^", ":"),
]


def rows(files, method):
    out = []
    for f in files:
        for line in open(T / f / "trials.jsonl"):
            r = json.loads(line)
            if r["method"] == method and r["scenario"] in ("S1", "S1L"):
                out.append((r["launch"]["tau_nom"], r["success"]))
    return out


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Documents/personal/pglpa_paper/rss/fig_deadline.pdf"
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                         "font.size": 8, "axes.linewidth": 0.8, "pdf.fonttype": 42, "mathtext.fontset": "stix"})
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    xs = list(range(len(BINS)))
    for label, method, files, col, mk, ls in SERIES:
        R = rows(files, method)
        ys, ns = [], []
        for lo, hi in BINS:
            q = [s for t, s in R if lo <= t < hi]
            ys.append(100 * sum(q) / len(q)); ns.append(len(q))
        ax.plot(xs, ys, ls, color=col, marker=mk, ms=4.5, lw=1.3, label=label, clip_on=False)
        print(label, [f"{y:.0f}% (n={n})" for y, n in zip(ys, ns)])
    ax.set_xticks(xs, [f"{lo:g}–{hi:g}" for lo, hi in BINS])
    ax.set_xlabel("Nominal time to the table edge (s)")
    ax.set_ylabel("Falls prevented (%)")
    ax.set_ylim(0, 105); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(-0.25, len(BINS) - 0.75)
    ax.grid(axis="y", color="0.85", lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(direction="out", length=3, width=0.8)
    ax.legend(frameon=False, fontsize=7, loc="lower right", handlelength=2.6, borderaxespad=0.3)
    fig.tight_layout(pad=0.4)
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=300)
    print("saved", out)


if __name__ == "__main__":
    main()
