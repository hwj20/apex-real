"""Set a real trial's outcome after looking at its frames (12/2: the automatic judge is not dependable).

    python scripts/real_label.py <trial dir> --fell 0|1 --touched 0|1 [--note "..."] [--sheet out.jpg]
--sheet alone writes the picture to look at: the ground-truth camera's first and last frame and the head's last.
The verified record goes to outcome.json (the automatic answer is kept inside it) and ~/pglpa_trials/real_verified.jsonl.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import api  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("trial", type=Path)
ap.add_argument("--fell", type=int)
ap.add_argument("--touched", type=int)
ap.add_argument("--note", default="")
ap.add_argument("--sheet", type=Path)
a = ap.parse_args()
d = a.trial.expanduser()
if a.sheet:
    g = sorted((d / "gt_cam").glob("*.jpg"), key=lambda p: float(p.stem))
    h = sorted((d / "rgbd").glob("*.npz"))
    ims = [cv2.resize(cv2.imread(str(g[i])), (480, 270)) for i in (0, len(g) // 2, len(g) - 1)]
    ims += [cv2.resize(cv2.imdecode(np.load(h[i])["jpg"], 1), (480, 270)) for i in (len(h) // 2, len(h) * 3 // 4, len(h) - 1)]
    cv2.imwrite(str(a.sheet), np.vstack([np.hstack(ims[:3]), np.hstack(ims[3:])]))
if a.fell is not None:
    res = json.loads((d / "result.json").read_text())
    old = json.loads((d / "outcome.json").read_text())
    out = {"fell": bool(a.fell), "touched": bool(a.touched)}
    rec = {"trial": d.name, "scenario": res["scenario"], "method": res["method"], "acted": res["acted"] is not None,
           "outcome": out, "success": api.success(res["scenario"], out, res["acted"]), "labelled_by": "review",
           "automatic": old.get("automatic", old["outcome"]), "note": a.note, "t": time.time()}
    (d / "outcome.json").write_text(json.dumps({**rec, "automatic": rec["automatic"]}, indent=1))
    with open(Path.home() / "pglpa_trials" / "real_verified.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("verified:", d.name, out, "success", rec["success"], "| automatic said", {k: rec["automatic"].get(k) for k in ("fell", "touched")})
