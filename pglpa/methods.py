"""Every method of the paper behind one call: make(name).begin(robot); then step(obs) -> pipeline.StepResult (12/2).

The paper's method (12/2, as in APEX with a do-nothing test): the graph picks the risky pairs, physics rolls out doing
nothing and then every candidate, and the language model decides every time from those outcomes.

    pglpa          graph -> rollouts -> the language model chooses from the rollout outcomes (no reflex, no Stage II)
    pglpa_trained  the same with the graph's physics from the trained network (graphnet) instead of the formulas
    llm_state      APEX's baseline: the language model gets the state as text and names the skill call itself
    vlm_direct     a vision-language model gets the head image and names the skill call (vlm_direct2: two frames)
    reactive_ttc   a fixed time-to-contact rule
    none           never acts (what happens by itself)
    pglpa_nodesc   as pglpa, but the prompt lacks the candidates' outcome numbers (they are still physics-screened)
  not the paper's method (kept for the 12/1 study): pglpa_reflex (reflex path), pglpa_full (reflex + Stage II),
  no_trigger, n1, n4, n16 (variants of pglpa_reflex).
"""
from __future__ import annotations

from . import baselines, pipeline, skills

PIPE = {  # name -> PGLPA(...) arguments
    "pglpa": dict(method="pglpa_stage1", reflex=False),
    "pglpa_trained": dict(method="pglpa_stage1", reflex=False, trained_graph=True),
    "pglpa_nodesc": dict(method="llm_graph", reflex=False),
    "pglpa_notrigger": dict(method="pglpa_stage1", reflex=False, graph_trigger=False),
    "pglpa_reflex": dict(method="pglpa_stage1"),
    "pglpa_full": dict(method="pglpa_full"),
    "no_trigger": dict(method="pglpa_full", graph_trigger=False),
    "no_reflex": dict(method="pglpa_full", reflex=False),
    "n1": dict(method="pglpa_full", n_samples=1), "n4": dict(method="pglpa_full", n_samples=4),
    "n16": dict(method="pglpa_full", n_samples=16),
}
# reactive_ttc20 / reactive_ttc25: the same rule with a threshold of 2.0 / 2.5 s (its sensitivity to the one number)
OTHER = ("llm_state", "vlm_direct", "vlm_direct2", "reactive_ttc", "reactive_ttc20", "reactive_ttc25",
         "reactive_ttc_base", "reactive_ttc20_base", "vla_openvla", "llm_rule", "none")
NAMES = tuple(PIPE) + OTHER


class Method:
    def __init__(self, name: str):
        if name not in NAMES:
            raise ValueError(f"unknown method {name}: one of {NAMES}")
        self.name, self.robot, self.pipe = name, None, None
        self.stage1_s = skills.STAGE1_S          # the planner's estimate of its own time, kept from trial to trial
        self.llm_s = skills.LLM_S
        self.needs_images = name.startswith("vlm") or name.startswith("vla")
        self.streaming = name.startswith("vla")  # acts at every tick (api.run_trial); shown the robot's own arm
        self.vla = None

    def begin(self, robot: skills.RobotPose) -> "Method":
        """A new trial with the robot standing at `robot`."""
        self.robot = robot
        if self.name.startswith("vla"):
            self.vla = baselines.VLAHand(robot)
        if self.name in PIPE:
            self.pipe = pipeline.PGLPA(robot, **PIPE[self.name])
            self.pipe.stage1_s, self.pipe.llm_s = self.stage1_s, self.llm_s
            for dy in (0.0, *skills.BASE_SHIFTS):        # what each arm can bar from here and from every base
                for arm in ("left", "right"):            # shift: worked out before the trial, not during a decision
                    skills.block_targets(skills.shifted(robot, dy), arm)
        return self

    @property
    def calls(self):
        return self.pipe.calls if self.pipe is not None else None

    @property
    def weights(self):
        return self.pipe.weights if self.pipe is not None else None

    def recheck(self, obs):
        """With an action under way: is the harm it went out for still coming? None = this method does not look
        again (it has no prediction to look with)."""
        return self.pipe.still_harmful(obs.belief) if self.pipe is not None else None

    def step(self, obs) -> pipeline.StepResult:
        n = self.name
        if n == "none":                          # the robot never steps in: what happens by itself
            return pipeline.StepResult(pipeline.Decision(False, "never acts", None, path="dismiss_graph"), None)
        if n.startswith("reactive_ttc"):
            num = n[12:].replace("_base", "")
            return pipeline.reactive_ttc(obs.belief, self.robot, float(num) / 10 if num else 1.5,
                                         base=n.endswith("_base"))
        if n == "llm_state":
            return baselines.llm_state(obs.belief, self.robot)
        if n == "llm_rule":
            return baselines.llm_rule(obs.belief, self.robot)
        if n.startswith("vla"):
            return self.vla.step(obs.image())
        if n.startswith("vlm"):
            prev = None
            if n == "vlm_direct2":
                e = obs.earlier() if obs.earlier is not None else None
                if e is None:                    # no earlier frame yet: nothing to compare
                    return pipeline.StepResult(pipeline.Decision(False, "waiting for a second frame", None,
                                                                 path="dismiss_graph"), None)
                prev = {"bgr": e[0], "dt": e[1]}
            return baselines.vlm_direct({"bgr": obs.image(), "K": obs.K}, obs.T_WC, self.robot, obs.belief, prev=prev)
        res = self.pipe.step(obs.belief, age=obs.age)
        self.stage1_s, self.llm_s = self.pipe.stage1_s, self.pipe.llm_s
        return res


def make(name: str) -> Method:
    return Method(name)
