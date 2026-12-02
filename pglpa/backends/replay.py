"""A recorded trial played back behind api.Backend (12/2): the head's recorded RGB-D frames go through the same
perception as live and the method decides as it would have - a method busy computing misses the frames that arrived
meanwhile (its measured compute time on the recording's clock). Nothing moves; what a recorded world did cannot change,
so finish() only reports what the recording's own outcome label says would have happened with the robot still.
"""
from __future__ import annotations

import json
from pathlib import Path

from .. import api, d415, exec as X, scene_config, trial_log


class ReplayBackend:
    def __init__(self, trial_dir: Path, model_dir: Path):
        from ..perception.gaussian import GaussianPerception, SceneModel
        self.dir = Path(trial_dir)
        self.per = GaussianPerception(SceneModel.load(model_dir), scene_config.TABLE)
        if (self.dir / "d415").exists():               # an E1 recording (the head's stream), else a trial's own frames
            self.it = iter(d415.Recording(self.dir / "d415").frames(with_depth=True))
        else:
            self.it = (trial_log.load_frame(q) for q in trial_log.frames(self.dir))
        self.t, self.busy_until, self.t0, self.done = 0.0, 0.0, None, False
        self.frames, self.n, self.robot, self.first = [], 0, None, None
        while self.robot is None and not self.done:    # where the robot stands: the first frames' camera pose
            self.first = self.observe()
        self.until = float("inf")                      # the trial ends with the recording (now() -> inf)

    def now(self) -> float:
        return float("inf") if self.done else max(self.t, self.busy_until)

    def observe(self):
        if self.first is not None:                     # the observation that located the robot is the first tick
            o, self.first = self.first, None
            return o
        f = next(self.it, None)
        if f is None:
            self.done = True
            return None
        b = self.per.update(f)
        if self.per.T_WC is None:
            return None
        self.t = f["t"]
        self.t0 = self.t0 if self.t0 is not None else self.t
        if self.robot is None:
            self.robot = X.robot_pose(self.per.T_WC, tuple(f["head"]), {})
        self.n += 1
        self.frames = (self.frames + [(f["t"], f["bgr"])])[-8:]
        if self.t < self.busy_until:
            return None
        F = list(self.frames)

        def earlier():
            old = [(t, im) for t, im in F[:-1] if F[-1][0] - t >= 0.25]
            return (old[-1][1], F[-1][0] - old[-1][0]) if old else None
        return api.Obs(b, self.per.T_WC, f["K"], image=lambda: f["bgr"], earlier=earlier)

    def spent(self, seconds: float) -> None:
        self.busy_until = self.t + seconds

    def act(self, action, method=None) -> None:
        self.t_act = max(self.t, self.busy_until) - self.t0     # s after the recording's first located frame

    def finish(self, scenario: str, acted) -> dict:
        p = self.dir / "outcome.json"
        label = json.loads(p.read_text()) if p.exists() else {}
        return {"outcome": {"recorded": label.get("event"), "frames": self.n,
                            "acted_at_s": getattr(self, "t_act", None)}, "success": None}
