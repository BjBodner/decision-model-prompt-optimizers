"""Start-up shared by the adapter scripts: puts the repository root on the import path and runs one optimizer."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from decision_opt import core as C  # noqa: E402
from decision_opt import data  # noqa: E402


def main(fw, runner, doc):
    """`python adapters/<fw>_adapter.py --ds <dataset>`: one run of `runner(R)` on one dataset."""
    ap = argparse.ArgumentParser(description=doc.split("\n\n")[0])
    ap.add_argument("--ds", required=True, choices=data.DATASETS)
    ap.add_argument("--force", action="store_true", help="run even if the run folder already holds a result.json")
    a = ap.parse_args()
    R = C.Run(a.ds, fw)
    if (R.G / "result.json").exists() and not (C.DRY or a.force):
        raise SystemExit(f"{a.ds} {fw} already finished: {R.G / 'result.json'}")
    R.log(type="start", dry=C.DRY)
    t0 = time.time()
    runner(R)
    print(f"{a.ds} {fw}: {(time.time() - t0) / 60:.1f} min")
