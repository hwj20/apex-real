"""Tables II and IV from the trial directories (plan §7: '结果汇总脚本直接从这些目录生成三张表的 LaTeX 行，不手抄数字').
Table III comes from e1_replay.py --eval.

    PYTHONPATH=~/Documents/personal/pglpa $PY scripts/tables.py ~/pglpa_trials/trial_* [--table 2|4]

Per trial: meta.json (scenario, method, variant), decision.json (present = it acted), outcome.json (operator:
success/failure type), timing.json, calls.jsonl.
Table II (per scenario x method): ISR = success share on S1/S2/S4; FIR = share that acted on S3 (benign); misses =
share that never acted on S1/S2/S4; margin = the chosen candidate's time margin; latency = frame stamp -> action
decided; reflex = share of actions through the reflex path.
Table IV (per variant on S1+S3): ISR (S1), FIR (S3), simulator and language-model calls per minute.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(d: Path) -> dict | None:
    try:
        meta = json.loads((d / "meta.json").read_text())
    except FileNotFoundError:
        return None
    if meta.get("scenario") not in ("S1", "S2", "S3", "S4"):
        return None
    t = {"dir": d.name, "scenario": meta["scenario"], "method": meta.get("method"),
         "variant": json.dumps(meta.get("variant", {}), sort_keys=True), "backend": meta.get("backend")}
    dec = d / "decision.json"
    t["acted"] = dec.exists()
    if t["acted"]:
        x = json.loads(dec.read_text())
        t["path"] = x["decision"]["path"]
        t["latency"] = x["t"] - x["stamp"]
    out = d / "outcome.json"
    t["outcome"] = json.loads(out.read_text()) if out.exists() else None
    st = d / "stage1.jsonl"
    if t["acted"] and st.exists():
        rows = [json.loads(l) for l in open(st)]
        idx = json.loads(dec.read_text())["decision"].get("candidate_idx")
        if rows and idx is not None and idx < len(rows[-1]["candidates"]):
            t["margin"] = rows[-1]["candidates"][idx]["outcome"]["time_margin"]
    calls = d / "calls.jsonl"
    if calls.exists():
        rows = [json.loads(l) for l in open(calls)]
        if len(rows) >= 2:
            dur = max(1e-6, rows[-1]["stamp"] - rows[0]["stamp"])
            t["sim_per_min"] = 60 * rows[-1].get("sim", 0) / dur
            t["llm_per_min"] = 60 * rows[-1].get("llm", 0) / dur
    return t


def pct(v):
    return "--" if v is None else f"{100 * v:.0f}"


def num(v, f="{:.2f}"):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f.format(v)


def table2(trials):
    g = defaultdict(list)
    for t in trials:
        g[(t["scenario"], t["method"])].append(t)
    lines = []
    for (sc, m), ts in sorted(g.items()):
        lab = [t for t in ts if t["outcome"] is not None]
        if sc == "S3":
            isr, fir = None, np.mean([t["acted"] for t in ts]) if ts else None
            miss = None
        else:
            isr = np.mean([bool(t["outcome"]["success"]) for t in lab]) if lab else None
            fir, miss = None, np.mean([not t["acted"] for t in ts])
        mar = [t["margin"] for t in ts if "margin" in t]
        lat = [t["latency"] for t in ts if "latency" in t]
        refl = [t["path"] == "reflex" for t in ts if t["acted"]]
        lines.append(f"{sc} & {m} & {len(ts)} & {pct(isr)} & {pct(fir)} & {pct(miss)} & "
                     f"{num(np.median(mar) if mar else None)} & {num(np.median(lat) if lat else None)} & "
                     f"{pct(np.mean(refl) if refl else None)} \\\\")
    return "% scenario & method & n & ISR & FIR & miss & margin (s) & latency (s) & reflex %\n" + "\n".join(lines)


def table4(trials):
    g = defaultdict(list)
    for t in trials:
        if t["scenario"] in ("S1", "S3"):
            g[(t["variant"], t["backend"])].append(t)
    lines = []
    for (v, b), ts in sorted(g.items()):
        s1 = [t for t in ts if t["scenario"] == "S1" and t["outcome"] is not None]
        s3 = [t for t in ts if t["scenario"] == "S3"]
        sim = [t["sim_per_min"] for t in ts if "sim_per_min" in t]
        lm = [t["llm_per_min"] for t in ts if "llm_per_min" in t]
        lines.append(f"{v} ({b}) & {len(ts)} & {pct(np.mean([t['outcome']['success'] for t in s1]) if s1 else None)} & "
                     f"{pct(np.mean([t['acted'] for t in s3]) if s3 else None)} & "
                     f"{num(np.mean(sim) if sim else None, '{:.0f}')} & {num(np.mean(lm) if lm else None, '{:.1f}')} \\\\")
    return "% variant (backend) & n & ISR (S1) & FIR (S3) & sim calls/min & LLM calls/min\n" + "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trials", nargs="+", type=Path)
    ap.add_argument("--table", choices=("2", "4", "all"), default="all")
    a = ap.parse_args()
    trials = [t for t in (load(d) for d in a.trials) if t]
    if a.table in ("2", "all"):
        print(table2(trials))
    if a.table in ("4", "all"):
        print(table4(trials))


if __name__ == "__main__":
    main()
