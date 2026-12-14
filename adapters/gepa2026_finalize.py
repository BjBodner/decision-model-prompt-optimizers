"""Finalize a GEPA-2026 run that was stopped by hand, from GEPA's saved state, with no new optimizer-LLM calls.

GEPA's own result rule is applied to <run>/gepa_state/gepa_state.bin (loaded with pickle, as gepa 0.1.4's
GEPAState.load does): the best candidate is the one with the highest mean validation subscore (the confidence-blend
score) over the 300 validation items; ties go to the lower index, as `GEPAResult.best_idx` does. The pick is re-scored
on validation (a cache hit) for its accuracy, then registered as "stopped early". The paper's Banking77 GEPA-2026 run
was stopped by the author after 4 iterations and 9 candidates and finalized this way; the pick was the start set.

The state file is a pickle written by your own run: never load a state file from an untrusted source.

  python adapters/gepa2026_finalize.py --ds b77
"""
from __future__ import annotations

import argparse
import json
import pickle

import _common
from _common import C
from decision_opt import data
from decision_opt import score as S

FW = "gepa2026"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=data.DATASETS)
    a = ap.parse_args()
    R = C.Run(a.ds, FW)
    if (R.G / "result.json").exists() and not C.DRY:
        raise SystemExit(f"already finalized: {R.G / 'result.json'}")
    st = pickle.loads((R.G / "gepa_state" / "gepa_state.bin").read_bytes())
    agg = []
    for v in st["prog_candidate_val_subscores"]:
        vals = list(v.values()) if isinstance(v, dict) else list(v)
        assert len(vals) == len(R.val), "a candidate lacks a full validation score"
        agg.append(sum(vals) / len(vals))
    best_idx = max(range(len(agg)), key=lambda i: (agg[i], -i))
    best = st["program_candidates"][best_idx]
    cand = {"instruction": best["instruction"], "descriptions": {n: best[n] for n in R.names}}
    v = S.score_candidate(R, cand, list(R.val), detail=False)
    if not v["ok"]:
        raise SystemExit(f"validation failed: {v['why']}")
    n_llm = len(list((R.G / "llm").glob("*.json"))) if (R.G / "llm").exists() else R.n_llm
    stopped = f"stopped by the author after {st['i']} iterations, {len(agg)} candidates; finalized from gepa_state.bin"
    note = ("GEPA-2026: confidence blend score, SameParentSampling(4), 5 weakness slots per minibatch, run to the $3 "
            f"cap; stopped early: {stopped}. Pick = GEPA's best by mean validation score"
            + (" (the start set itself)" if best_idx == 0 else ""))
    out = S.register(R, cand, note=note, llm_calls=n_llm, val_score=agg[best_idx], val_acc=v["accuracy"],
                     chosen=best_idx, n_candidates=len(agg), val_scores=[round(x, 4) for x in agg], stopped=stopped)
    print(json.dumps(dict(out, chosen=best_idx, val_acc=v["accuracy"], val_scores=[round(x, 4) for x in agg])))


if __name__ == "__main__":
    main()
