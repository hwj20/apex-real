"""Language arbitration (paper Sec. IV-D; plan §3 llm/) and the language model's cached judgments.

arbitrate(): a compact textual rendering of the subgraph, the do-nothing outcome and the surviving candidates'
outcome descriptors in; a structured answer out (JSON schema enforced by vLLM): intervene yes/no with a reason, the
preferred candidate's index, and constraints drawn from the fixed predicate vocabulary (types.PREDICATES). The model
sees numbers but produces none that reach the controller.

vulnerability(): w(c_i, c_j) in [0, 1] for the risk graph, once per label pair. physics_ranges(): plausible mass and
friction ranges per label, once per label (paper Sec. IV-A). Both cached on disk across runs.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import requests

from . import site
from .types import Decision, OutcomeDescriptor, Predicate, PREDICATES, SceneBelief

URL = os.environ.get("PGLPA_LLM_URL", "http://127.0.0.1:8000/v1")
MODEL = os.environ.get("PGLPA_LLM_MODEL", "qwen3-vl-8b")
# The judgments asked once per label and cached (vulnerability, mass and friction ranges, shape) are not pressed for
# time, so they may come from a larger model than the one that decides in the loop (12/3: the 8B gave 'an empty
# aluminium can bumps into a full unopened beer can' 0.8, speaking of glass shards; the 32B 0.3). A run that uses
# another judge keeps its own cache file.
JUDGE_URL = os.environ.get("PGLPA_JUDGE_URL", URL)
JUDGE_MODEL = os.environ.get("PGLPA_JUDGE_MODEL", MODEL)
CACHE = Path(os.environ.get("PGLPA_LLM_CACHE", Path.home() / ".cache" / "pglpa_llm.json"))
_key = None


def _api_key() -> str:
    global _key
    if _key is None:
        _key = os.environ.get("PGLPA_LLM_KEY") or subprocess.run(
            ["ssh", "-o", "BatchMode=yes", site.get("llm_key_ssh"), "cat " + site.get("llm_key_path")],
            capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL).stdout.strip()
    return _key


def chat_json(prompt: str, schema: dict, max_tokens: int = 200, timeout: float = 15.0,
              image_jpg: bytes | list[bytes] | None = None, judge: bool = False) -> tuple[dict, str, float]:
    """(parsed answer, raw text, seconds). The schema is enforced by the server (structured outputs). image_jpg:
    one image, or several in order, for the vision-language model to see with the prompt (the VLM-direct baseline)."""
    t = time.perf_counter()
    content = prompt
    if image_jpg is not None:
        import base64
        imgs = [image_jpg] if isinstance(image_jpg, bytes) else list(image_jpg)
        content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"
                                                              + base64.b64encode(j).decode()}} for j in imgs]
        content.append({"type": "text", "text": prompt})
    r = requests.post(f"{JUDGE_URL if judge else URL}/chat/completions",
                      headers={"Authorization": f"Bearer {_api_key()}"},
                      json={"model": JUDGE_MODEL if judge else MODEL, "max_tokens": max_tokens, "temperature": 0,
                            "messages": [{"role": "user", "content": content}],
                            "response_format": {"type": "json_schema",
                                                "json_schema": {"name": "answer", "schema": schema}},
                            # the JSON grammar allows any run of whitespace, and now and then the model fills its
                            # whole token budget with newlines (12/1: ~2 s lost and an unreadable reply)
                            "guided_whitespace_pattern": " ?"},
                      timeout=timeout)
    r.raise_for_status()
    raw = r.json()["choices"][0]["message"]["content"]
    try:
        return json.loads(raw), raw, time.perf_counter() - t
    except json.JSONDecodeError as e:                     # the caller may still find its answer in the text
        e.raw = raw
        raise


def chat_text(prompt: str, max_tokens: int = 1000, timeout: float = 120.0, temperature: float = 0.0,
              frequency_penalty: float = 0.0, seed: int | None = None) -> str:
    """A plain answer, no schema (a program the model writes: wrapped in JSON, 12/3, it ran out of its token budget
    inside the string)."""
    r = requests.post(f"{URL}/chat/completions", headers={"Authorization": f"Bearer {_api_key()}"},
                      json={"model": MODEL, "max_tokens": max_tokens, "temperature": temperature,
                            "frequency_penalty": frequency_penalty, **({"seed": seed} if seed is not None else {}),
                            "messages": [{"role": "user", "content": prompt}]}, timeout=timeout)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------- cached judgments
def _cache() -> dict:
    try:
        return json.loads(CACHE.read_text())
    except Exception:                                     # noqa: BLE001 - a missing or broken cache starts empty
        return {}


def _save(c: dict) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(c, indent=1))


def vulnerability(label_a: str, label_b: str) -> float:
    """How bad it is if this happens, 0..1: label_b == 'fall' -> the object a falls off the table; else a and b
    collide at walking pace. Cached per pair."""
    c = _cache()
    key = f"w|{label_a}|{label_b}"
    if key not in c:
        what = (f"a {label_a} falls off a table onto the floor" if label_b == "fall"
                else f"a rolling {label_a} bumps into a {label_b} at about 0.3 m/s, which may knock the {label_b} "
                     f"over or push it along")       # 12/1: without the consequence a can on a glass bottle was 0.2
        ans, _, _ = chat_json(
            f"A household robot watches a table. How undesirable is it if {what}? Consider breakage, spills, "
            f"injury, mess, and harm to a soft or valuable thing. Answer with a number from 0 (harmless) to 1 "
            f"(clearly harmful), and one short reason.",
            {"type": "object", "properties": {"w": {"type": "number", "minimum": 0, "maximum": 1},
                                              "reason": {"type": "string", "maxLength": 160}},
             "required": ["w", "reason"]},
            max_tokens=120, judge=True)  # 60 cut a reason mid-string: truncated JSON (11/27)
        c[key] = {"w": float(ans["w"]), "reason": ans["reason"]}
        _save(c)
    return c[key]["w"]


def shape_of(label: str) -> str:
    """The primitive a label's object is closest to: 'sphere', 'box' or 'cylinder', cached. Only breaks a tie between
    proxy fits (gaussian.fit_proxy): the geometry decides when it can."""
    c = _cache()
    key = f"shape|{label}"
    if key not in c:
        ans, _, _ = chat_json(f"Which simple shape is a typical {label} closest to: sphere, box or cylinder?",
                              {"type": "object", "properties": {"shape": {"enum": ["sphere", "box", "cylinder"]}},
                               "required": ["shape"]}, max_tokens=20, judge=True)
        c[key] = ans["shape"]
        _save(c)
    return c[key]


def physics_ranges(label: str) -> dict:
    """{'mass': (lo, hi) kg, 'friction': (lo, hi)} for a label, from the language model, cached."""
    c = _cache()
    key = f"phys|{label}"
    if key not in c:
        # grams: asked for kg, the model gave a tennis ball 55-60 'kg' (11/27); grams is how people say it
        ans, _, _ = chat_json(
            f"A {label} on a table, taken as it is named: if the name says what state it is in (full, empty, "
            f"unopened, ...), that is its state; if it does not, it may be anywhere between empty and full. Its "
            f"total mass in grams, contents included, at the lightest and at the heaviest it can then be, and a "
            f"range for its sliding friction coefficient on a laminate table.",
            {"type": "object", "properties": {"grams_lightest": {"type": "number"}, "grams_heaviest": {"type": "number"},
                                              "mu_lo": {"type": "number"}, "mu_hi": {"type": "number"}},
             "required": ["grams_lightest", "grams_heaviest", "mu_lo", "mu_hi"]}, max_tokens=60, judge=True)
        # 12/1: asked for one range, 'aluminum can' came back 10-15 g (empty only); the two states make it say both.
        # 12/3: until now the question asked for lightest (empty) to heaviest (full) whatever the name said, and a
        # 'full unopened beer can' and an 'empty aluminium can' both came back 14-420 g. Labels cached before
        # (the cans and bottle of the 12/3 batches) keep the answers those batches ran with.
        lo, hi = sorted((ans["grams_lightest"], ans["grams_heaviest"]))
        c[key] = {"mass": (lo / 1000.0, hi / 1000.0), "friction": (ans["mu_lo"], ans["mu_hi"])}
        _save(c)
    return c[key]


# ---------------------------------------------------------------- arbitration
def render(belief: SceneBelief, sub, screen) -> str:
    """The compact text the model reads: the risky edges with labels and relative motion, the do-nothing outcome,
    and one line per surviving candidate."""
    objs = {o.id: o for o in belief.objects}
    lines = ["Objects on the table (W: metres, table frame):"]
    for o in belief.objects:
        lines.append(f"- id {o.id}: {o.label}{' (to protect)' if o.protected else ''}, at ({o.p[0]:.2f}, {o.p[1]:.2f}), "
                     f"moving {float((o.v[:2] ** 2).sum()) ** 0.5:.2f} m/s")
    lines.append("Risky relations:")
    for e in sub.edges:
        if e.kind == "fall":
            lines.append(f"- {objs[e.i].label} reaches the table edge in {e.tau:.1f} s")
        else:
            lines.append(f"- {objs[e.i].label} and {objs[e.j].label} come within {max(e.d_min, 0):.2f} m in {e.tau:.1f} s")
    if screen.hazard:
        haz = objs[screen.hazard]
        lines.append(f"If the robot does nothing: harm in {screen.p_null * 100:.0f}% of simulated futures, the first "
                     f"involving the {haz.label} (id {haz.id}, the endangered object), about {screen.tau:.2f} s from now.")
    lines.append("Candidate interventions (simulated on the same futures):")
    for k, (a, o) in enumerate(screen.candidates):
        dy = a.params.get("base_dy", 0.0)
        move = f" after the base shifts {abs(dy) * 100:.0f} cm to its {'left' if dy > 0 else 'right'}" if dy else ""
        # each number with what it means (12/3, held-out seed 4: given 'time margin -0.36 s, closest pass 0.27 m' the
        # 8B model praised the 'tightest margin' and the 'minimal closest pass' and chose by them)
        when = (f"the hand is in place {o.time_margin:.2f} s before the harm is due" if o.time_margin >= 0 else
                f"the hand is in place only {-o.time_margin:.2f} s AFTER the harm is due (late)")
        lines.append(f"[{k}] {a.skill} with the {a.arm} arm{move}: harm still in {o.p_harm * 100:.0f}% of futures; {when}; "
                     f"it stays {o.min_clearance:.2f} m clear of the other objects"
                     + (f"; side effects: {'; '.join(o.side_effects)}" if o.side_effects else ""))
    if screen.candidates:
        lines.append("(Fewer futures with harm is better; then a hand in place earlier; then more room to the other "
                     "objects.)")
    return "\n".join(lines)


DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "intervene": {"type": "boolean"},
        "reason": {"type": "string", "maxLength": 300},
        "candidate": {"type": "integer"},
        "constraints": {"type": "array", "items": {
            "type": "object",
            "properties": {"kind": {"type": "string", "enum": list(PREDICATES)},
                           "object": {"type": "string"}, "bound": {"type": "number", "enum": [0.1, 0.3]}},
            "required": ["kind", "object"]}},
    },
    "required": ["intervene", "reason", "candidate", "constraints"],
}


def decision_schema(belief: SceneBelief, hazard: str | None) -> dict:
    """DECISION_SCHEMA with each predicate kind's objects spelled out for this scene: no_contact only names objects
    other than the endangered one (any intervention touches that one; 11/27 the 8B model asked for no_contact on the
    egg it had to block, every time), the others any object on the table. Only meaningful predicates can be said."""
    ids = [o.id for o in belief.objects]
    others = [i for i in ids if i != hazard]
    kinds = []
    for kind in PREDICATES:
        objs = others if kind == "no_contact" else ids
        if not objs:
            continue
        props = {"kind": {"type": "string", "enum": [kind]}, "object": {"type": "string", "enum": objs}}
        req = ["kind", "object"]
        if kind == "max_contact_speed":
            props["bound"] = {"type": "number", "enum": [0.1, 0.3]}
            req.append("bound")
        kinds.append({"type": "object", "properties": props, "required": req, "additionalProperties": False})
    sch = json.loads(json.dumps(DECISION_SCHEMA))
    sch["properties"]["constraints"]["items"] = {"anyOf": kinds}
    return sch


# the decision first and the reason last: a reason that runs into the token limit (3 of 1334 answers on 12/2, each
# 1.5 s and 'unreadable') then costs the reason, not the decision
CHOICE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["intervene", "candidate", "reason"],
                 "properties": {"intervene": {"type": "boolean"}, "candidate": {"type": "integer"},
                                "reason": {"type": "string", "maxLength": 200}}}


def warm() -> float:
    """One throwaway decision, so that a trial's first real one is not the process's first request (12/2, the robot:
    the first request of a fresh process took 1.5-2 s - the key is fetched, the connection opened, the answer's
    grammar compiled - and the ones after it 0.3 s). -> its seconds."""
    return chat_json("Answer with intervene false, the reason 'warm-up', candidate -1.", CHOICE_SCHEMA, max_tokens=40)[2]


def arbitrate(belief: SceneBelief, sub, screen, constraints: bool = False) -> tuple[Decision, dict]:
    """-> (Decision, record for llm.json: prompt, raw reply, latency).
    constraints: also ask for predicates the motion must respect (only Stage II reads them). Without Stage II the
    model is asked for what is used and no more: whether, why, which (12/2, the robot: the unused list of
    constraints made a reply take 1.45 s where the answer itself takes about half of that)."""
    prompt = (f"You supervise a robot that is busy with its own task. Something on the table may come to harm. "
              f"Decide whether the robot should step in, and if so with which candidate.\n\n{render(belief, sub, screen)}"
              f"\n\nAnswer: intervene (true/false), a one-sentence reason, the index of the best candidate (-1 if "
              f"none)")
    if constraints:
        vocab = "\n".join(f"- {k}: {v}" for k, v in PREDICATES.items())
        prompt += f", and any constraints the motion must respect, chosen only from this list:\n{vocab}"
    else:
        prompt += "."
    try:
        ans, raw, dt = chat_json(prompt, decision_schema(belief, screen.hazard) if constraints else CHOICE_SCHEMA,
                                 max_tokens=300 if constraints else 120)
    except ValueError as e:                              # a reply cut off before its end: the decision stands at
        import re                                        # its beginning; without one, the next tick asks again
        raw = getattr(e, "raw", "")
        m = re.search(r'"intervene"\s*:\s*(true|false)\s*,\s*"candidate"\s*:\s*(-?\d+)', raw)
        if m is None:
            return (Decision(False, f"unreadable reply ({type(e).__name__})", None, path="dismiss_llm"),
                    {"prompt": prompt, "error": str(e)[:200], "raw": raw[:300], "model": MODEL})
        ans, dt = {"intervene": m.group(1) == "true", "candidate": int(m.group(2)), "reason": "(reply cut off)"}, float("nan")
    k = int(ans.get("candidate", -1))
    ok = 0 <= k < len(screen.candidates)
    cons = [Predicate(c["kind"], {kk: v for kk, v in c.items() if kk != "kind"}) for c in ans.get("constraints", [])]
    d = Decision(intervene=bool(ans["intervene"]) and ok, reason=ans.get("reason", ""), candidate_idx=k if ok else None,
                 constraints=cons, path="full" if ans["intervene"] and ok else "dismiss_llm")
    return d, {"prompt": prompt, "raw": raw, "parsed": ans, "latency_s": dt, "model": MODEL}
