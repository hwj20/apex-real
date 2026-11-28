"""Build the gaussian backend's scene model (plan §4.3, offline) from views of the RESTING scene, then (with
--label) name each object with the VLM and ask its physics ranges. Every view must see corner tags.

    # live, from the head camera at its current pose (nothing moves):
    PYTHONPATH=~/Documents/personal/pglpa $PY scripts/gaussian_build.py
    # live, turning the head through poses (pan,tilt in degrees; the head moves: someone present):
    ... scripts/gaussian_build.py --heads "-20,35;0,35;20,35"
    # from a Pi recording of the resting scene (every 10th depth frame):
    ... scripts/gaussian_build.py --rec ~/pglpa_trials/scan_1128/d415

Output: --out (default ~/pglpa_trials/scene_model): objects.json + one .npz per object.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "xlr"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import d415, scene_config                              # noqa: E402
from pglpa.perception.gaussian import SceneModel                  # noqa: E402

OUT = Path.home() / "pglpa_trials" / "scene_model"


def live_frames(heads: str | None, width: int) -> list[dict]:
    from xlerobot_api import client
    r = client.XLeRobot()
    poses = [tuple(map(float, h.split(","))) for h in heads.split(";")] if heads else [None]
    out = []
    for hp in poses:
        if hp is not None:
            r.head(*hp, wait=True)
        for _ in range(2):                    # the first frame after a move may predate it
            f = r.rgbdt(width)
        if f["depth"] is None:
            print("no depth:", r.depth_why)
            continue
        out.append(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", help='head poses "pan,tilt;pan,tilt" (moves the head)')
    ap.add_argument("--rec", type=Path, help="a Pi recording's d415 directory instead of live frames")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--label", action="store_true", help="name objects with the VLM (needs the 8000 tunnel)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.rec:
        rec = d415.Recording(a.rec)
        frames = [f for k, f in enumerate(rec.frames(with_depth=True)) if k % a.every == 0 and f.get("depth") is not None]
    else:
        frames = live_frames(a.heads, a.width)
    print(len(frames), "views")
    model = SceneModel.build(frames, scene_config.TABLE)
    if a.label:
        from pglpa.perception.apriltag import AprilTagPerception
        tp = AprilTagPerception({}, scene_config.TABLE)
        tp.update({**frames[0], "t": 0.0})
        model.label(frames[0], tp.T_WC)
    model.save(a.out)
    for o in model.objects.values():
        print(o.id, o.label, o.geom.kind, [round(s, 3) for s in o.geom.size], "at", o.T_rest[:3, 3].round(3).tolist(),
              f"{len(o.mu)} Gaussians", {k: round(v * 1000, 1) for k, v in o.fit_rms.items()}, "mm")
    print("saved", a.out)


if __name__ == "__main__":
    main()
