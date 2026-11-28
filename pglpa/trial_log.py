"""One directory per trial (plan §7). Raw sensor data first: every frame the run saw goes to disk, so any method can be
replayed offline on the same data.

trial_<id>/
  meta.json   scenario, objects, speed level, method, variant, perception backend, seed, code commit, hardware
  rgbd/frame_NNNNN.npz   the head's RGB-D frames (jpg, depth_mm, K, t, odometry, head) - stands in for d415.bag
  gt_cam/    the ground-truth camera's frames (jpg + its own timestamps)
  beliefs.jsonl  graph.jsonl  stage1.json  llm.json  stage2.json  exec.jsonl  timing.json  outcome.json
"""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from .types import to_jsonable

ROOT = Path.home() / "pglpa_trials"


def code_commit() -> str:
    try:
        repo = Path(__file__).resolve().parents[1]
        h = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                           timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True,
                               timeout=5).stdout.strip()
        return (h or "no-git") + ("-dirty" if dirty else "")
    except Exception:                                    # noqa: BLE001 - metadata only
        return "unknown"


def hardware() -> dict:
    return {"workstation": platform.node(), "cpu_count": __import__("os").cpu_count(), "gpu": "none (no NVIDIA GPU "
            "on the workstation, checked 11/27); 3DGS on styx H200 MIG 3g.71gb", "llm": "qwen3-vl-8b FP8 on styx vLLM",
            "camera": "RealSense D415 head, depth Z16 848x480@15 Hz, colour 1280x720", "robot": "XLeRobot (Pi 5)"}


class Trial:
    def __init__(self, trial_id: str | None = None, root: Path = ROOT, **meta):
        self.id = trial_id or time.strftime("%m%d_%H%M%S")
        self.dir = Path(root) / f"trial_{self.id}"
        (self.dir / "rgbd").mkdir(parents=True, exist_ok=True)
        (self.dir / "gt_cam").mkdir(exist_ok=True)
        self.meta = {"id": self.id, "created": time.time(), "code": code_commit(), "hardware": hardware(), **meta}
        self.write("meta.json", self.meta)
        self._n = 0
        self._files = {}

    def write(self, name: str, obj) -> None:
        (self.dir / name).write_text(json.dumps(to_jsonable(obj), indent=1))

    def append(self, name: str, obj) -> None:
        """One JSON line to name (beliefs.jsonl, graph.jsonl, exec.jsonl)."""
        if name not in self._files:
            self._files[name] = open(self.dir / name, "a")
        self._files[name].write(json.dumps(to_jsonable(obj)) + "\n")
        self._files[name].flush()

    def frame(self, f: dict) -> int:
        """A head RGB-D frame (client.XLeRobot.rgbdt()'s dict) to rgbd/; -> its index."""
        k = self._n
        extra = {} if f.get("depth") is None else {"depth_mm": np.round(f["depth"] * 1000).astype(np.uint16)}
        np.savez_compressed(self.dir / "rgbd" / f"frame_{k:05d}.npz",
                            jpg=cv2.imencode(".jpg", f["bgr"], [cv2.IMWRITE_JPEG_QUALITY, 92])[1], K=f["K"],
                            t=np.float64(f["t"]), odometry=np.asarray(f.get("odometry", [0, 0, 0]), float),
                            head=np.asarray(f.get("head", [0, 0]), float), **extra)
        self._n += 1
        return k

    def gt_frame(self, img: np.ndarray, t: float) -> None:
        cv2.imwrite(str(self.dir / "gt_cam" / f"{t:.4f}.jpg"), img)

    def close(self) -> None:
        for fh in self._files.values():
            fh.close()


def frames(trial_dir) -> list[Path]:
    return sorted(Path(trial_dir).glob("rgbd/frame_*.npz"))


def load_frame(path) -> dict:
    z = np.load(path)
    return {"bgr": cv2.imdecode(z["jpg"], cv2.IMREAD_COLOR), "depth": z["depth_mm"] / 1000.0 if "depth_mm" in z.files
            else None, "K": z["K"], "t": float(z["t"]), "odometry": z["odometry"], "head": z["head"]}
