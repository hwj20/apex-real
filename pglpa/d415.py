"""Reading a raw head recording (the Pi's record.py: ~/pglpa_rec/<name>/, copied into trial_<id>/d415/).

Recording(dir).frames() yields the colour frames in order as the perception backends' frame dicts:
{'bgr', 'depth' (m on the colour pixels, from the raw depth frame nearest in time, or None), 'K', 't', 'head',
'odometry', 'depth_dt' (colour minus depth exposure time)}. Depth is registered to the colour on demand, so a
backend that only needs colour (apriltag) never pays for it.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from . import site

sys.path.insert(0, str(Path.home() / "xlr"))

PI = site.get("pi")
SSH = ["-o", "BatchMode=yes", "-o", "HostKeyAlias=" + site.get("pi_host_alias")]


class Recording:
    def __init__(self, d):
        self.dir = Path(d)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        rows = [json.loads(l) for l in open(self.dir / "frames.jsonl")]
        self.color = sorted((r for r in rows if r["kind"] == "c"), key=lambda r: r["t"])
        self.depth = sorted((r for r in rows if r["kind"] == "d"), key=lambda r: r["t"])
        self._td = np.array([r["t"] for r in self.depth])
        self.K = np.array(self.meta["color_K"], float)

    def __len__(self):
        return len(self.color)

    def depth_near(self, t: float, max_dt: float = 0.1):
        """(metres on the colour pixels, colour minus depth time) of the raw depth frame nearest t, or (None, None)."""
        if not len(self._td):
            return None, None
        j = int(np.argmin(np.abs(self._td - t)))
        if abs(self._td[j] - t) > max_dt:
            return None, None
        from xlerobot_api import depth as D
        raw = cv2.imread(str(self.dir / f"d_{self.depth[j]['k']:05d}.png"), cv2.IMREAD_UNCHANGED)
        fx, fy, cx, cy = self.meta["depth_K"]
        w, h = self.meta["color_size"]
        m = D.register(raw * self.meta["depth_scale"], D.intrinsics(fx, cx, cy, fy), self.K,
                       tuple(self.meta["depth_to_color"]), (h, w))
        return m, t - self._td[j]

    def frame(self, i: int, with_depth: bool = False) -> dict:
        r = self.color[i]
        f = {"bgr": cv2.imread(str(self.dir / f"c_{r['k']:05d}.jpg")), "K": self.K, "t": r["t"],
             "head": r["head"], "odometry": r["odometry"], "depth": None, "depth_dt": None}
        if with_depth:
            f["depth"], f["depth_dt"] = self.depth_near(r["t"])
        return f

    def frames(self, with_depth: bool = False):
        for i in range(len(self)):
            yield self.frame(i, with_depth)


def fetch(name: str, dest) -> Path:
    """Copy the Pi's ~/pglpa_rec/<name>/ to dest (rsync: resumable over a slow link)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "--partial", "-e", "ssh " + " ".join(SSH), f"{PI}:pglpa_rec/{name}/", str(dest) + "/"],
                   check=True, stdin=subprocess.DEVNULL)
    return dest
