"""Finalize a ProTeGi run that was stopped by hand, from its last saved round, with no new optimizer-LLM calls.

A ProTeGi run saves every round's beam to <run>/rounds/round_NN.json (the beam keys plus every pool candidate as a diff
from the start set). This applies ProTeGi's own final rule (protegi_adapter.run_protegi): score each beam candidate on
the 300 validation items and keep the best validation accuracy, ties broken on mean p(gold). The pick is registered
as "stopped early". The paper's Banking77 ProTeGi run was stopped by the author in round 6 of 9 and finalized this way
(`--round 6`).

  python adapters/protegi_finalize.py --ds b77 --round 6        # DOPT_DRY=1 for the random scorer
"""
from __future__ import annotations

import argparse
import json

import _common
from _common import C
from decision_opt import data
from decision_opt import score as S
import protegi_adapter as PG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=data.DATASETS)
    ap.add_argument("--round", type=int, help="saved round to finalize from (default: the last one)")
    ap.add_argument("--of", type=int, default=9, help="rounds the full run would have had (for the note)")
    a = ap.parse_args()
    R = C.Run(a.ds, PG.FW)
    if (R.G / "result.json").exists() and not C.DRY:
        raise SystemExit(f"already finalized: {R.G / 'result.json'}")
    saved = sorted((R.G / "rounds").glob("round_*.json"))
    if not saved:
        raise SystemExit(f"no saved rounds in {R.G / 'rounds'}")
    f = R.G / "rounds" / f"round_{a.round:02d}.json" if a.round else saved[-1]
    rnd = int(f.stem.split("_")[1])
    rec = json.loads(f.read_text(encoding="utf-8"))
    cands = []
    for k in [b["key"] for b in rec["beam"]]:
        d = rec["candidates"][k]
        c = {"instruction": d.get("instruction") or R.instr0, "descriptions": dict(R.seed) | d.get("descriptions", {})}
        assert PG.ckey(c) == k, f"candidate {k} does not rebuild from its diff"
        cands.append(c)
    seed_val = S.score_candidate(R, S.seed_candidate(R), list(R.val), detail=False).get("accuracy")
    vals = []
    for c in cands:
        res = S.score_candidate(R, c, list(R.val), detail=False)
        if not res["ok"]:
            raise SystemExit(f"validation failed for {PG.ckey(c)}: {res['why']}")
        vals.append((res["accuracy"], res["mean_p_gold"], c))
    val_acc, val_pg, best = max(vals, key=lambda v: (v[0], v[1]))
    beam_val = [dict(key=PG.ckey(c), val_acc=acc, val_p_gold=p) for acc, p, c in vals]
    R.log(type="final", best=PG.ckey(best), val_acc=val_acc, beam_val=beam_val, finalized_by="protegi_finalize.py")
    C.jwrite(R.G / "best.json", best)
    n_llm = len(list((R.G / "llm").glob("*.json"))) if (R.G / "llm").exists() else R.n_llm
    stopped = f"stopped by the author, round {rnd} of {a.of}; finalized from the saved round-{rnd} beam"
    note = (f"ProTeGi (Pryzant et al., EMNLP 2023) re-implemented; stopped early: {stopped}. Final rule as in the "
            "method: best validation accuracy in the beam of 4 (tie-break mean p(gold)).")
    out = S.register(R, best, note=note, llm_calls=n_llm, val_acc=val_acc, val_p_gold=val_pg, seed_val_acc=seed_val,
                     beam_val=beam_val, rounds=rnd, stopped=stopped, settings=PG.settings(), best_key=PG.ckey(best))
    print(json.dumps(dict(out, val_acc=val_acc, seed_val=seed_val, beam_val=beam_val)))


if __name__ == "__main__":
    main()
