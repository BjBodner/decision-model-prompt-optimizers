"""Score a finished description set once on held-out or fresh items, or on another decision model (transfer).

Held-out and fresh scoring is outside the search cap; each call has its own cap (--max-usd). Output: an .npz with
idx (item ids), z (log-probabilities, items x options, canonical option order), refused (item ids the model refused),
sha256 (of the scored set), model. These are the per-item score files in data/<ds>/.

  python -m decision_opt.evaluate heldout  --ds b77 --fw gepa                 # runs/b77/gepa/result.json
  python -m decision_opt.evaluate fresh    --ds b77 --fw gepa
  python -m decision_opt.evaluate heldout  --ds b77 --set names|oneline       # the two references
  python -m decision_opt.evaluate transfer --ds b77 --fw reapo --model gemini|pplx13 [--from-data]
  add --from-data to score the shipped set data/<ds>/runs/<fw>/result.json instead of your own run
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import core as C
from . import data
from . import decision_model as dm


def score_file(D, label, desc, instr, idx, f, max_usd=1.0, model=C.MODEL):
    f = Path(f)
    if f.exists():
        print(f"  {f}: already scored")
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    run, ledger = C.scorer(D, label, max_usd, model)
    Z = run(np.array(idx), desc, instr)
    np.savez_compressed(f, idx=np.array(idx), z=Z, sha256=C.sha({"d": desc, "i": instr or D["instr"]}),
                        refused=np.array(sorted(run.refused), dtype=int), model=dm.MODELS[model]["model_id"])
    if run.refused:
        print(f"  {len(run.refused)} refusals recorded (dropped from both sides of every paired test)")
    y = np.array([D["gold"][int(i)] for i in idx])
    print(f"  {f}: acc {100 * (C.pred_pg(Z, y)[0] == y).mean():.1f}; {ledger.summary()}")


def the_set(a, D):
    if a.set == "names":
        return {n: "" for n in D["names"]}, None
    if a.set == "oneline":
        return data.oneline(a.ds), None
    f = (data.DATA / a.ds / "runs" / a.fw / "result.json") if a.from_data else (C.RUNS / a.ds / a.fw / "result.json")
    r = C.jread(f)
    return r["descriptions"], r.get("instruction")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["heldout", "fresh", "transfer"])
    ap.add_argument("--ds", required=True, choices=data.DATASETS)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fw")
    g.add_argument("--set", choices=["names", "oneline"])
    ap.add_argument("--model", default=C.MODEL, choices=list(dm.MODELS))
    ap.add_argument("--from-data", action="store_true")
    ap.add_argument("--max-usd", type=float, default=1.0)
    a = ap.parse_args()
    if a.split == "fresh":
        D, idx = data.fresh_items(a.ds)
    else:
        D = data.load(a.ds)
        idx = D["held"]
    desc, instr = the_set(a, D)
    name = a.fw or a.set
    if a.split == "transfer":
        out = C.RUNS / a.ds / "transfer" / a.model / f"{name}.npz"
    elif a.set:
        out = C.RUNS / a.ds / "references" / a.set / f"{a.split}.npz"
    else:
        out = C.RUNS / a.ds / name / f"{a.split}.npz"
    score_file(D, f"{a.ds} {a.model} {name}-{a.split}", desc, instr, idx, out, a.max_usd,
               a.model if a.split == "transfer" else C.MODEL)


if __name__ == "__main__":
    main()
