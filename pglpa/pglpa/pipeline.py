"""The PGLPA control loop (paper Alg. 1) and its method variants for Table II / IV (plan §6).

step(belief) runs one perception tick's worth of decision:
  graph -> trigger? -> Stage I (do nothing: p_null, tau; candidates) -> reflex if the margin cannot wait for the
  language model, else LLM arbitration -> Stage II (pglpa_full) -> Decision + Action.
Every stage is timed (timing.StageTimer) and its output is returned for the trial log.

Methods: 'pglpa_full' (Stage II: CEM refinement under the language model's predicates), 'pglpa_stage1', 'llm_graph' (no rollout
descriptors in the prompt), 'reactive_ttc'. 'vlm_direct' needs the image and lives in baselines (not yet).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import graph, llm, skills, stage1, stage2
from .timing import StageTimer
from .types import Action, Decision, SceneBelief

LLM_EXPECTED = 1.0          # s: the arbitration latency the reflex path assumes (M1 replaces it with a measurement)
NO_ROLLOUT = ("llm_graph",)


@dataclass
class StepResult:
    decision: Decision
    action: Action | None
    sub: graph.Subgraph | None = None
    screen: stage1.Screen | None = None
    llm_record: dict | None = None
    timing: list = field(default_factory=list)
    stage2_record: dict | None = None


CALM = 3            # looks in a row without harm before a hand under way is called back (about half a second)


class PGLPA:
    def __init__(self, robot: skills.RobotPose, method: str = "pglpa_full", n_samples: int = stage1.N_SAMPLES,
                 use_llm_weights: bool = True, reflex: bool = True, graph_trigger: bool = True,
                 trained_graph: bool = False):
        """E3 ablations (plan §6): graph_trigger=False rolls out every tick (every tracked object dynamic);
        n_samples=1 is the single-sample rollout; reflex=False always waits for the language model."""
        self.robot, self.method, self.n, self.reflex, self.trigger = robot, method, n_samples, reflex, graph_trigger
        self.trained_graph = trained_graph            # the graph's physics from the trained network (graphnet)
        self.stage1_s = skills.STAGE1_S               # s: Stage I with candidates, a running mean of its own runs
        self.llm_s = skills.LLM_S                     # s: the language model's answer, a running mean likewise
        self.weights = graph.Weights(ask=llm.vulnerability if use_llm_weights else None)
        self.calls = {"sim": 0, "llm": 0}
        self.hazard = None                            # the body the last screening found in danger
        self.calm = 0                                 # looks in a row, with an action under way, that found no harm

    def still_harmful(self, belief: SceneBelief) -> bool | None:
        """With an action under way: is the harm it went out for still coming? False only once CALM looks in a row
        have found none - calling a hand back is itself a decision, and one look is one frame's velocity (12/2 sim:
        a single frame with the can's speed read at 0.03 instead of 0.12 m/s called back hands that would have been
        in place a second before the can). None: the body the action went out for is not in this belief - not
        seeing it is no news about it."""
        if self.hazard is not None and all(o.id != self.hazard for o in belief.objects):
            return None
        sub = graph.risk_graph(belief, self.weights, trained=self.trained_graph)
        harm = False
        if sub.triggered:
            # can harm be ruled out? asked with the least deceleration the observation allows: to start out, a
            # suspicion is enough; to turn back, it takes proof that the thing stops by itself
            scr = stage1.screen(belief, sub, self.weights, None, n=self.n, least_decel=True)
            self.calls["sim"] += 1
            harm = scr.p_null >= stage1.ETA
        self.calm = 0 if harm else self.calm + 1
        return self.calm < CALM

    def step(self, belief: SceneBelief, age: float = skills.FRAME_AGE) -> StepResult:
        """age: how old the belief is as it is handed over (s since the image's exposure)."""
        T = StageTimer()
        with T("graph"):
            sub = graph.risk_graph(belief, self.weights, trained=self.trained_graph)
        if not self.trigger:                          # no trigger: everything is simulated, every tick
            sub = graph.Subgraph(sub.edges, sub.r_t, [o.id for o in belief.objects])
        elif not sub.triggered:
            return StepResult(Decision(False, "graph: nothing risky", None, path="dismiss_graph"), None, sub,
                              timing=T.records)
        with T("stage1"):
            # the hand starts only when all of this is over: the belief's age now, this screening and the language
            # model's answer. (Until 12/2 night the answer's own 0.3-0.6 s and the wait for the frame were left
            # out: every hand was planned to arrive that much earlier than it could, and those planned to be just
            # in time were still moving when the can met them and batted it away.)
            scr = stage1.screen(belief, sub, self.weights, self.robot, n=self.n,
                                lag=age + self.stage1_s + self.llm_s)
        self.calls["sim"] += 1 + len(scr.candidates)
        self.hazard = scr.hazard or self.hazard
        if scr.candidates:                            # the planner's own time, as it runs here (it is part of the lag)
            self.stage1_s = 0.5 * self.stage1_s + 0.5 * scr.seconds
        if scr.p_null < stage1.ETA:
            return StepResult(Decision(False, f"do nothing: harm in {scr.p_null:.0%} of futures", None,
                                       path="dismiss_stage1"), None, sub, scr, timing=T.records)
        if not scr.candidates:                        # nothing the robot can reach: asking the LLM only loses time
            return StepResult(Decision(False, "no reachable action", None, path="dismiss_stage1"), None, sub, scr,
                              timing=T.records)
        # an action that does not lower the harm the rollouts see is no action (12/1 sim: reflexes fired with
        # margins of -0.4 to -3 s, every rollout still harmed, and the arm swung for nothing)
        viable = [(i, a, o) for i, (a, o) in enumerate(scr.candidates) if o.p_harm < scr.p_null_w - 1e-9]
        if not viable:
            return StepResult(Decision(False, f"no action lowers the harm ({scr.p_null:.0%})", None,
                                       path="dismiss_stage1"), None, sub, scr, timing=T.records)
        if self.reflex and viable and max(o.time_margin for _, _, o in viable) < LLM_EXPECTED:
            clean = [v for v in viable if not v[2].side_effects] or viable
            i, a, o = min(clean, key=lambda v: (v[2].p_harm, -v[2].time_margin))
            return StepResult(Decision(True, f"reflex: margin {o.time_margin:.2f} s is shorter than arbitration",
                                       i, path="reflex"), a, sub, scr, timing=T.records)
        with T("llm"):
            if self.method in NO_ROLLOUT:
                bare = stage1.Screen(scr.p_null, scr.tau, scr.hazard,
                                     [(a, o.__class__(np.nan, o.time_margin, np.nan, 0.0)) for a, o in scr.candidates],
                                     scr.null_rollouts)
                d, rec = llm.arbitrate(belief, sub, bare, constraints=self.method == "pglpa_full")
            else:
                d, rec = llm.arbitrate(belief, sub, scr, constraints=self.method == "pglpa_full")
        self.calls["llm"] += 1
        self.llm_s = 0.5 * self.llm_s + 0.5 * (T.records[-1]["t1"] - T.records[-1]["t0"])
        action = scr.candidates[d.candidate_idx][0] if d.intervene else None
        rec2 = None
        if action is not None and self.method == "pglpa_full":
            with T("stage2"):
                action, rec2 = stage2.synthesize(action, d.constraints, belief, sub, self.weights, self.robot, scr.tau,
                                                 n=self.n, t_start=T.records[0]["t0"], late=scr.window - 0.5)
            self.calls["sim"] += len(rec2["iterations"]) * stage2.POP
        return StepResult(d, action, sub, scr, rec, T.records, rec2)


def reactive_ttc(belief: SceneBelief, robot: skills.RobotPose, ttc_threshold: float = 1.5,
                 base: bool = False) -> StepResult:
    """Baseline: the nearest approaching pair (or edge) below a time-to-contact threshold gets a fixed BLOCK at the
    predicted meeting point, no physics, no semantics.
    base (12/3, added after the final batch: without it the rule could not win a launch beyond the arm's reach by
    construction): where no arm reaches the point from where the robot stands, the smallest sideways base shift
    (the method's own steps, skills.BASE_SHIFTS) from which one does; the threshold then grows by the time the base
    needs, so that the rule sets out early enough to get there."""
    T = StageTimer()
    with T("graph"):
        sub = graph.risk_graph(belief, graph.Weights(ask=lambda a, b: 1.0))
    if not sub.edges or sub.edges[0].tau > ttc_threshold + (skills.t_base(max(skills.BASE_SHIFTS)) if base else 0.0):
        return StepResult(Decision(False, "ttc above threshold", None, path="dismiss_graph"), None, sub,
                          timing=T.records)
    e = sub.edges[0]
    o = belief.by_id(e.i)
    p = o.p + o.v * e.tau
    yaw = float(np.arctan2(o.v[1], o.v[0]))
    def block(dy):
        rob = skills.shifted(robot, dy) if dy else robot
        for arm in ("left", "right"):
            if skills.reachable(rob, arm, p):
                par = {"point": p.tolist(), "yaw": yaw, "frac": 1.0, **({"base_dy": dy} if dy else {})}
                a = Action("BLOCK", par, skills.exec_time(robot, arm, p, dy) if dy else skills.t_move(robot, arm, p), arm)
                if skills.feasible(robot, a):          # the arm's own kinematics (it applies base_dy itself)
                    return a
        return None
    a = block(0.0)
    if a is not None:                                  # within reach from here: the rule as it always was
        if e.tau <= ttc_threshold:
            return StepResult(Decision(True, f"ttc {e.tau:.2f} s", 0, path="full"), a, sub, timing=T.records)
        return StepResult(Decision(False, "ttc above threshold", None, path="dismiss_graph"), None, sub, timing=T.records)
    for dy in (sorted(skills.BASE_SHIFTS, key=abs) if base else ()):
        if e.tau > ttc_threshold + skills.t_base(dy):  # this shift does not need it to set out yet
            continue
        a = block(dy)
        if a is not None:
            return StepResult(Decision(True, f"ttc {e.tau:.2f} s", 0, path="full"), a, sub, timing=T.records)
    return StepResult(Decision(False, "ttc: out of reach", None, path="dismiss_graph"), None, sub, timing=T.records)
