"""Review a finished run: what it changed, and its held-out accuracy against the one-line start (paired test).

  python compare_sets.py --ds <key> --fw <optimizer> [--data <DOPT_DATA>] [--runs <DOPT_RUNS>] [--split heldout|fresh]

Reads <data>/<ds>/oneline.json, dataset.json and splits.json, <runs>/<ds>/<fw>/result.json, and the score files that
`python -m decision_opt.evaluate` writes: <runs>/<ds>/references/{names,oneline}/<split>.npz and
<runs>/<ds>/<fw>/<split>.npz. Makes no API call.

Prints (1) every changed field, before and after, with word counts and markers worth a human look (quotes, "e.g.",
"for example", "such as": the rules forbid example requests in descriptions); (2) accuracy of names-only, one-line
and the run's set where scored; (3) the paired comparison with the one-line start: b = items only the run's set gets
right, c = items only the start gets right, exact two-sided McNemar p (the paper's test). Refused items are dropped
from both sides. Needs numpy.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

MARKERS = re.compile(r"(?i)[\"“”]|\be\.g\.|\bfor example\b|\bsuch as\b|\bfor instance\b")


def jread(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def correct(npz: Path, gold: dict) -> dict:
    """{item id: 1/0} for the scored items that were not refused."""
    with np.load(npz, allow_pickle=False) as z:
        idx, Z, refused = z["idx"], z["z"], set(int(i) for i in z["refused"])
    out = {}
    for i, row in zip(idx.tolist(), Z):
        if i in refused or not np.isfinite(row).any():
            continue
        out[int(i)] = int(int(np.argmax(row)) == gold[int(i)])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ds", required=True)
    ap.add_argument("--fw", required=True)
    ap.add_argument("--data", default=os.environ.get("DOPT_DATA", "data"))
    ap.add_argument("--runs", default=os.environ.get("DOPT_RUNS", "runs"))
    ap.add_argument("--split", choices=["heldout", "fresh"], default="heldout")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    data, runs = Path(a.data) / a.ds, Path(a.runs) / a.ds
    card, start = jread(data / "dataset.json"), jread(data / "oneline.json")
    res = jread(runs / a.fw / "result.json")
    if res.get("dry"):
        print("NOTE: this result.json comes from a dry run (random scorer, stub writer); its texts mean nothing.\n")

    print(f"== {a.fw} on {a.ds}: changed fields")
    pairs = [("instruction", card["instruction"], res.get("instruction") or card["instruction"])]
    pairs += [(n, start.get(n, ""), res["descriptions"].get(n, start.get(n, ""))) for n in card["names"]]
    changed = [(n, old, new) for n, old, new in pairs if " ".join(old.split()) != " ".join(new.split())]
    for n, old, new in changed:
        flag = "  [review: " + ", ".join(sorted({m.group(0).lower() for m in MARKERS.finditer(new)})) + "]" \
            if MARKERS.search(new) else ""
        print(f"- {n}{flag}\n    before ({len(old.split())} words): {old}\n    after  ({len(new.split())} words): {new}")
    n_opt = sum(1 for n, _, _ in changed if n != "instruction")
    print(f"{n_opt} of {len(card['names'])} descriptions changed; instruction "
          f"{'changed' if any(n == 'instruction' for n, _, _ in changed) else 'unchanged'}\n")

    sp = jread(data / "splits.json")
    gold = {int(i): int(g) for i, g in sp["gold"].items()}
    files = {"names": runs / "references" / "names" / f"{a.split}.npz",
             "oneline": runs / "references" / "oneline" / f"{a.split}.npz",
             a.fw: runs / a.fw / f"{a.split}.npz"}
    scored = {k: correct(f, gold) for k, f in files.items() if f.exists()}
    print(f"== {a.split} accuracy")
    for k, f in files.items():
        if k in scored:
            v = scored[k]
            print(f"  {k:12s} {100 * sum(v.values()) / max(1, len(v)):5.1f}  ({len(v)} items)")
        else:
            print(f"  {k:12s}   -    (not scored: {f})")
    if "oneline" in scored and a.fw in scored:
        s, r = scored["oneline"], scored[a.fw]
        ids = sorted(set(s) & set(r))
        b = sum(1 for i in ids if r[i] and not s[i])
        c = sum(1 for i in ids if s[i] and not r[i])
        diff = 100 * (b - c) / max(1, len(ids))
        print(f"\n== {a.fw} vs one-line start on {len(ids)} paired items: {diff:+.1f} points "
              f"(b={b}, c={c}, exact McNemar p={mcnemar_p(b, c):.3g})")


if __name__ == "__main__":
    main()
