"""The real robot behind api.Backend (12/2; the live loop of scripts/s1_run.py).

observe(): one head RGB-D frame from the Pi (stamped on the workstation's clock) through the perception backend
(the Gaussian scene model, markerless; 'apriltag' is the offline oracle). act(): the executor moves the arm (and the
base) with a re-check every perception tick - only with arm=True, otherwise the decision is logged and nothing moves
(a dry run). finish(): the ground-truth webcam's recording labels the outcome. Everything is logged per plan §7
into ~/pglpa_trials/trial_<id>/.

Only run with arm=True when someone is watching (the user's rule: no arm motion unattended).
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path.home() / "xlr"))

from .. import api, exec as X, graph, gt, scene_config, skills, stage1      # noqa: E402
from ..sim import rollout                                            # noqa: E402
from ..timing import now, pi_to_ws, sync_pi                          # noqa: E402
from ..trial_log import Trial                                        # noqa: E402
from ..types import to_jsonable                                      # noqa: E402


def screen_record(scr) -> dict:
    return {"p_null": scr.p_null, "tau": scr.tau, "hazard": scr.hazard, "seconds": scr.seconds,
            "candidates": [{"action": to_jsonable(a), "outcome": to_jsonable(o)} for a, o in scr.candidates]}


class RealBackend:
    def __init__(self, obj: str, model_dir: Path, arm: bool = False, perception: str = "gaussian", width: int = 640,
                 gt_cam: int | None = 0, seconds: float = 10.0, locate_s: float = 8.0, **meta):
        from xlerobot_api import client
        self.r = client.XLeRobot()
        skills.BLOCK_PITCH = -35.0                         # the hand tilted down: see skills.BLOCK_PITCH (12/3)
        # the arm's timing with that hand, measured 12/3 on three trials' joint logs: first motion 0.20-0.23 s after
        # the command, the tip within 2 cm of its goal 1.7-2.1 s after it (0.23-0.26 m of travel); the level hand
        # of 12/1 (skills.ARM_SPEED 0.227, ARM_START 0.107, as simulated) was 0.5-0.8 s faster
        skills.ARM_START, skills.ARM_SPEED = 0.21, 0.15
        if perception == "gaussian":
            from ..perception.gaussian import GaussianPerception, SceneModel
            self.per = GaussianPerception(SceneModel.load(model_dir), scene_config.TABLE)
        else:
            from ..perception.apriltag import AprilTagPerception
            self.per = AprilTagPerception(scene_config.with_llm_physics(scene_config.OBJECTS), scene_config.TABLE)
        self.obj, self.model_dir, self.arm, self.width = obj, model_dir, arm, width
        self.trial = Trial(None, object=obj, arm=arm, backend=perception, setup=scene_config.describe(), **meta)
        self.state0 = self.r.state()
        self.timing, self.frames, self.latest, self.seen = [], [], None, None
        self.ex, self.method, self.fetcher, self.first, self.called_back = None, None, None, None, False
        self.stop, self.stats, self.gtt = threading.Event(), {}, None
        if gt_cam is not None:
            self.gtt = threading.Thread(target=gt.record, args=(gt_cam, self.trial, self.stop, self.stats, scene_config.TABLE),
                                        daemon=True)
            self.gtt.start(); time.sleep(1.5)              # the webcam's exposure settles
        off = sync_pi()                                    # the Pi stamps frames on its own clock (65 ms off on 11/29)
        self.trial.meta["clock_offset"] = off
        self.robot = None
        t_give_up = now() + locate_s                       # where the robot stands: the first frames' camera pose
        while self.robot is None and now() < t_give_up:
            self.observe()
        if self.robot is None:
            raise RuntimeError("the head camera could not be located on the table (corner tags in view?)")
        self.until = now() + seconds                       # the trial's clock is the workstation's

    def now(self) -> float:
        return now()

    def _fetch(self) -> None:
        """The head's frames and perception on their own thread, one frame after another, whatever the method is
        doing: the loop always gets the newest belief, and the tracker never misses frames because the method is
        thinking. (12/2, first hand push: fetching inside the loop at 1280 px gave 3 frames a second and a can at
        0.3 m/s was lost between frames; 640 px arrive in 0.14 s. 12/2, simulation: a tracker that paused during a
        decision came back with a wrong velocity, and the hand was called back for it.)"""
        from xlerobot_api import client
        r = client.XLeRobot()                              # its own connection
        while not self.stop.is_set():
            t_req = now()
            try:
                f = r.rgbdt(self.width)
            except Exception as e:                         # a dropped request: the next one
                print("frame fetch failed:", repr(e)[:80], flush=True)
                time.sleep(0.05)
                continue
            f["t"] = pi_to_ws(f["t"])
            t0 = now()
            b = self.per.update(f)
            self.timing.append({"stage": "frame", "t0": t_req, "t1": t0, "dt": t0 - t_req, "age": t0 - f["t"]})
            self.timing.append({"stage": "perception", "t0": t0, "t1": now(), "dt": now() - t0})
            self.trial.frame(f)
            if self.per.T_WC is None:
                continue
            self.trial.append("beliefs.jsonl", b)
            with self.fresh:
                self.newest = (f, b)
                self.fresh.notify_all()

    def observe(self):
        if self.fetcher is None:
            self.fresh, self.newest, self.taken = threading.Condition(), None, None
            self.fetcher = threading.Thread(target=self._fetch, daemon=True)
            self.fetcher.start()
        with self.fresh:                                   # the newest belief not yet handed out
            if not self.fresh.wait_for(lambda: self.newest is not None and self.newest is not self.taken, timeout=2.0):
                return None
            self.taken = self.newest
            f, b = self.taken
        if self.robot is None:
            self.robot = X.robot_pose(self.per.T_WC, tuple(f["head"]), self.state0)
            self.trial.meta["T_W_body"] = self.robot.T_W_body.tolist(); self.trial.write("meta.json", self.trial.meta)
        self.latest = b
        if self.first is None and len(b.objects):
            self.first = b                                 # what stood on the table when the trial began
        self.frames = (self.frames + [(f["t"], f["bgr"])])[-8:]
        F = list(self.frames)

        def earlier():                                     # the newest frame at least 0.25 s before this one
            old = [(t, im) for t, im in F[:-1] if F[-1][0] - t >= 0.25]
            return (old[-1][1], F[-1][0] - old[-1][0]) if old else None
        return api.Obs(b, self.per.T_WC, f["K"], image=lambda: f["bgr"], earlier=earlier)

    def spent(self, seconds: float) -> None:               # the time has passed by itself
        pass

    def log_step(self, obs, res, compute: float) -> None:
        """run_trial's on_step: the per-tick records of plan §7."""
        tr, stamp = self.trial, obs.belief.stamp
        self.timing.extend(res.timing)
        if res.stage2_record is not None:
            tr.append("stage2.jsonl", {"stamp": stamp, **res.stage2_record})
        tr.append("graph.jsonl", {"stamp": stamp, "r_t": res.sub.r_t if res.sub else None,
                                  "edges": to_jsonable(res.sub.edges if res.sub else []),
                                  "decision": to_jsonable(res.decision), "compute": compute})
        if res.screen is not None:
            tr.append("stage1.jsonl", {"stamp": stamp, **screen_record(res.screen)})
        if res.llm_record is not None:
            tr.append("llm.jsonl", {**res.llm_record, "decision": to_jsonable(res.decision)})
        if res.action is None and res.decision.path != "dismiss_graph":
            print(res.decision.path, res.decision.reason, flush=True)

    def _still_harmful(self):
        """The executor's question while the arm moves: has the hand been called back? Whether the harm is still
        coming is decided in one place for every backend - api.run_trial asks the method on each new belief
        (PGLPA.still_harmful: the least deceleration the track allows, CALM looks in a row) and calls cancel()."""
        return False if self.called_back else None

    def cancel(self) -> None:
        self.called_back = True
        self.trial.append("exec.jsonl", {"t": now(), "cmd": "called back"})
        print("CALLED BACK: the harm is no longer coming", flush=True)

    def act(self, action, method=None) -> None:
        self.method = method
        self.trial.write("decision.json", {"t": now(), "action": to_jsonable(action)})
        print("ACT", action.skill, action.arm, "(moving)" if self.arm else "(dry run: nothing moves)", flush=True)
        if self.arm:
            self.ex = X.Executor(self.r, log=lambda rec: self.trial.append("exec.jsonl", rec))
            self.ex.start(action, self.robot, self._still_harmful)

    def finish(self, scenario: str, acted) -> dict:
        if self.ex is not None:
            self.ex.thread.join(10)
            self.trial.write("exec_result.json", self.ex.result)
        self.trial.write("timing.json", self.timing)
        time.sleep(1.0)                                    # the fall, if any, finishes on camera
        self.stop.set()
        if self.fetcher is not None:
            self.fetcher.join(3)                           # no frame is written after the trial is closed
        out = {"fell": None, "touched": None}
        if self.gtt is not None:
            self.gtt.join(5)
            self.trial.meta.update(**self.stats)
            try:                                           # labelled from the ground-truth camera, no operator:
                objs = self.per.model.objects              # the vision-language model on its first and last frame
                mover = next(o for o in objs.values() if self.obj in (o.id, o.label))
                there = {o.id for o in self.first.objects} if self.first is not None else set()
                other = next((o.label for o in objs.values() if o is not mover and o.id in there
                              and o.geom.size[-1] > 0.05), None)       # a standing thing that was on the table
                out = gt.judge(self.trial.dir, mover.label, other)
            except Exception as e:                         # noqa: BLE001 - keep the trial; label it later (e1_label)
                out["error"] = f"{type(e).__name__}: {e}"
        end = {"outcome": out, "success": api.success(scenario, out, acted)}
        self.trial.meta["scenario"] = scenario
        self.trial.write("meta.json", self.trial.meta)
        self.trial.write("outcome.json", {**end, "labelled_by": "gt_cam_vlm", "t": time.time()})
        self.dir = self.trial.dir
        self.trial.close()
        return {**end, "trial": str(self.dir), "exec": self.ex.result if self.ex else None}
