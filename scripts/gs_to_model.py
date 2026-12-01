"""A scene model whose objects carry the trained 3DGS (12/1): each object's Gaussians from the splat cut (gs_objects.py)
replace the depth-fused ones of the resting model, in its object frame; proxies, names and physics stay. The tracker
(GaussianPerception) and every replay read it like any scene model.

    PYTHONPATH=~/Documents/personal/pglpa $PY scripts/gs_to_model.py <splat objects dir> <scene model> <out model>
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa.perception.gaussian import SceneModel                   # noqa: E402

MAX_N = 2500          # per object: the tracker's registration cost grows with it (v1.1 objects held 1-2.5 k)


def main():
    src, base, out = (Path(p) for p in sys.argv[1:4])
    model = SceneModel.load(base)
    for o in model.objects.values():
        f = src / f"{o.id}.npz"
        if not f.exists():
            print(o.id, "no splat cut; keeps its depth-fused Gaussians"); continue
        z = np.load(f)
        keep = (z["opacity"] > 0.5) & (z["scales"].max(1) < 0.008)       # solid, not view-starved needles
        idx = np.flatnonzero(keep)
        if len(idx) > MAX_N:
            idx = np.random.default_rng(0).choice(idx, MAX_N, replace=False)
        T = o.T_rest
        o.mu = (z["means"][idx] - T[:3, 3]) @ T[:3, :3]
        o.rgb = z["rgb"][idx]
        o.scale = z["scales"][idx].mean(1)
        o.alpha = z["opacity"][idx]
        print(o.id, o.label, f"{len(idx)} splat Gaussians (of {len(z['opacity'])})")
    if out.exists():
        shutil.rmtree(out)
    model.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
