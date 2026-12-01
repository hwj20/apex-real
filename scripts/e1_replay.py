"""E1 offline replay (plan §6): a perception backend over recorded trials -> replay_<backend>/beliefs.jsonl and
predictions.json per trial; then, with --eval, the Table III numbers for the trials that have outcome.json.

    PYTHONPATH=~/Documents/personal/pglpa $PY scripts/e1_replay.py --backend apriltag|depth_cluster|gaussian [--eval] trial_dir ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import d415, e1, scene_config                   # noqa: E402
from pglpa.types import to_jsonable                         # noqa: E402


def backend(name: str, model: Path):
    if name == "apriltag":
        from pglpa.perception.apriltag import AprilTagPerception
        return AprilTagPerception(scene_config.with_llm_physics(scene_config.OBJECTS), scene_config.TABLE)
    if name == "depth_cluster":
        from pglpa.perception.depth_cluster import DepthClusterPerception
        return DepthClusterPerception(scene_config.TABLE)
    if name == "gaussian":
        from pglpa.perception.gaussian import GaussianPerception, SceneModel
        return GaussianPerception(SceneModel.load(model), scene_config.TABLE)
    raise SystemExit(f"unknown backend {name!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="apriltag")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--model", type=Path, default=Path.home() / "pglpa_trials" / "scene_model",
                    help="gaussian: the scene model (scripts/gaussian_build.py)")
    ap.add_argument("--name", help="the replay's name (default: the backend), e.g. gaussian_3dgs for the trained splat")
    ap.add_argument("trials", nargs="+", type=Path)
    a = ap.parse_args()
    name = a.name or a.backend
    for d in a.trials:
        meta = json.loads((d / "meta.json").read_text())
        out = d / f"replay_{name}"
        out.mkdir(exist_ok=True)
        with open(out / "beliefs.jsonl", "w") as fh:
            key = meta.get("object_id", meta["object"])
            obj = (scene_config.body_id(scene_config.ORACLE_TAG[key]) if key in scene_config.ORACLE_TAG
                   else scene_config.id_of(meta["object"])) if a.backend == "apriltag" else None
            res = e1.replay(d415.Recording(d / "d415"), backend(a.backend, a.model), obj,
                            log=lambda b: fh.write(json.dumps(to_jsonable(b)) + "\n"))
        e1.save(out / "predictions.json", res)
        print(d.name, f"seen {res['seen']}/{res['frames']}", "entry", res["entry_t"],
              [(p["after"], round(p.get("p_event", -1), 2), p.get("kind"), p.get("tau") and round(p["tau"], 2))
               for p in res["predictions"]])
    if a.eval:
        T = e1.evaluate(a.trials, name)
        for h, t in T.items():
            print(f"{h:.1f} s: {t['trials']} trials, lost {t['lost']}, accuracy {t['accuracy']}, |dtau| median "
                  f"{t['dtau_median_s']} s, position {t['dpos_median_cm']} cm, Brier {t['brier']}")
        print(e1.latex_row(name, T))


if __name__ == "__main__":
    main()
