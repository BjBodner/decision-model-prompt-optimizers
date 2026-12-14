"""The shared scorer and rule checker for whole candidates, as a Python API and as a command.

Adapters whose optimizer runs in-process call `score_candidate`; adapters whose optimizer runs in another Python
environment or drives Claude Code (EvoPrompt, SAMMO, ReAPO, FAPO) call the command, with this repository's Python
(DOPT_SCORER_PYTHON). Everything goes through core.Run: the same start set, 500 training / 300 validation items, the
text rules, the disk cache, the seeded option shuffles and the per-run search cap.

A candidate is a JSON file: {"instruction": "...", "descriptions": {"<option name>": "...", ...}}. Options left out
keep their one-line description; an unknown option name rejects the candidate.

  python -m decision_opt.score seed   --ds b77 --fw F --out cand.json      # the start candidate
  python -m decision_opt.score check  --ds b77 --fw F --cand cand.json     # rules only, no decision-model call
  python -m decision_opt.score train  --ds b77 --fw F --cand cand.json [--ids 1,2,3 | --n 100 --seed 0]
        # accuracy plus every misrouted training request (text, gold, chosen, p(gold)) and the top confused pairs
  python -m decision_opt.score val    --ds b77 --fw F --cand cand.json     # validation accuracy only (no texts)
  python -m decision_opt.score budget --ds b77 --fw F                      # search spend used / left
  python -m decision_opt.score final  --ds b77 --fw F --cand cand.json [--note "..."] [--llm-calls N]  # result.json

Output is one JSON object on stdout. DOPT_DRY=1 gives the random scorer (no API calls).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from . import core as C
from . import data

FRAMEWORKS = ["gepa", "textgrad", "trace", "mipro", "protegi", "evoprompt", "sammo", "gepa2026", "reapo", "fapo"]


def run(ds, fw):
    if fw not in FRAMEWORKS:
        raise SystemExit(f"unknown optimizer {fw}; one of {FRAMEWORKS}")
    return C.Run(ds, fw)


def seed_candidate(R):
    return {"instruction": R.instr0, "descriptions": dict(R.seed)}


def normalize(R, cand):
    """Full candidate: one-line text for missing options, whitespace collapsed. -> (instr, desc, unknown names)."""
    desc = dict(R.seed)
    unknown = [k for k in (cand.get("descriptions") or {}) if k not in desc]
    for k, v in (cand.get("descriptions") or {}).items():
        if k in desc:
            desc[k] = " ".join(str(v).split())
    instr = " ".join(str(cand.get("instruction") or R.instr0).split())
    return instr, desc, unknown


def violation(R, instr, desc):
    return C.candidate_violation(R, {"instruction": instr} | desc)


def score_candidate(R, cand, items, detail=True, split=None):
    """Score one candidate on the given items. Returns a dict; never raises on a rule or budget failure."""
    instr, desc, unknown = normalize(R, cand)
    if unknown:
        return {"ok": False, "why": f"unknown option names: {unknown[:5]}"}
    why = violation(R, instr, desc)
    if why:
        R.log(type="eval_rejected", why=why, n=len(items))
        return {"ok": False, "why": f"rule violation: {why}"}
    try:
        pred, pg = R.score(list(items), desc, instr)
    except C.BudgetOut:
        return {"ok": False, "why": "search budget exhausted", "budget_exhausted": True}
    acc = R.acc(items, pred)
    out = {"ok": True, "n": len(items), "accuracy": round(acc, 4),
           "mean_p_gold": round(float(np.mean([pg[i] for i in items])), 4)}
    if detail:
        errs, pairs = [], Counter()
        for i in items:
            if pred[i] != R.gold[i]:
                g, p = R.names[R.gold[i]], (R.names[pred[i]] if pred[i] >= 0 else "none")
                errs.append({"id": int(i), "request": R.texts[i], "gold": g, "chosen": p, "p_gold": round(pg[i], 3)})
                pairs[(g, p)] += 1
        out["errors"] = errs
        out["top_confused_pairs"] = [{"gold": g, "chosen": p, "count": c} for (g, p), c in pairs.most_common(15)]
        out["per_item"] = {int(i): {"pred": R.names[pred[i]] if pred[i] >= 0 else "none", "p_gold": round(pg[i], 4)}
                           for i in items}
    R.log(type="eval", n=len(items), acc=acc, split=split)
    return out


def budget(R):
    used = R.used()
    return {"search_usd_used": round(used, 4), "search_usd_left": round(max(0.0, C.SEARCH_CAP - used), 4),
            "cap": C.SEARCH_CAP}


def register(R, cand, note="", llm_calls=None, **extra):
    """Write <run>/result.json for a final candidate (it must pass the rules)."""
    instr, desc, unknown = normalize(R, cand)
    why = violation(R, instr, desc) or (f"unknown options {unknown}" if unknown else "")
    if why:
        raise SystemExit(f"final candidate breaks a rule: {why}")
    if llm_calls is not None:
        R.n_llm = int(llm_calls)
    R.finish(desc, instr, note=note, **extra)
    return {"ok": True, "result": str(R.G / "result.json")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["seed", "check", "train", "val", "budget", "final"])
    ap.add_argument("--ds", required=True, choices=data.DATASETS)
    ap.add_argument("--fw", required=True)
    ap.add_argument("--cand")
    ap.add_argument("--out")
    ap.add_argument("--ids")
    ap.add_argument("--n", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--note", default="")
    ap.add_argument("--llm-calls", type=int)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")                     # callers decode UTF-8 (requests contain non-ASCII)
    R = run(a.ds, a.fw)
    cand = json.loads(Path(a.cand).read_text(encoding="utf-8")) if a.cand else None
    if a.cmd == "seed":
        Path(a.out).write_text(json.dumps(seed_candidate(R), indent=1, ensure_ascii=False), encoding="utf-8")
        out = {"ok": True, "out": a.out}
    elif a.cmd == "check":
        instr, desc, unknown = normalize(R, cand)
        why = violation(R, instr, desc) or (f"unknown options {unknown}" if unknown else "")
        out = {"ok": not why, "why": why}
    elif a.cmd == "train":
        items = list(R.train)
        if a.ids:
            want = {int(x) for x in a.ids.split(",")}
            items = [i for i in items if i in want]
        elif a.n:
            items = [int(i) for i in np.random.default_rng(a.seed).choice(items, min(a.n, len(items)), replace=False)]
        out = score_candidate(R, cand, items, split="train") | {"split": "train"}
    elif a.cmd == "val":
        out = score_candidate(R, cand, list(R.val), detail=False, split="val") | {"split": "val"}
    elif a.cmd == "budget":
        out = budget(R)
    else:
        out = register(R, cand, a.note, a.llm_calls)
    if a.cmd in ("train", "val"):
        out |= budget(R)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
