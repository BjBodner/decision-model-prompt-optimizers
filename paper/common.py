"""Paths and loaders shared by the paper scripts. Everything is read from ../data by relative path; no API calls."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
DERIVED = HERE / "derived"
FIGS = HERE / "figs"
DSS = ["mtop", "b77", "clinc", "massive", "metatool"]
METHODS = ["mipro", "gepa", "trace", "textgrad", "fapo", "reapo"]
LABEL = {"mtop": "MTOP", "b77": "Banking77", "clinc": "CLINC150", "massive": "MASSIVE", "metatool": "MetaTool"}


def jread(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def card(ds):
    return jread(DATA / ds / "dataset.json")


def splits(ds):
    return jread(DATA / ds / "splits.json")


def gold(ds, fresh=False):
    sp = splits(ds)
    m = sp["fresh_gold"] if (fresh and ds == "mtop") else sp["gold"]
    return {int(i): int(g) for i, g in m.items()}


def held(ds):
    return [int(i) for i in splits(ds)["heldout"]]


def fresh_ids(ds):
    return [int(i) for i in splits(ds)["fresh"]]


def oneline(ds):
    return jread(DATA / ds / "oneline.json")


def result(ds, m):
    return jread(DATA / ds / "runs" / m / "result.json")


def run_file(ds, m, split):
    """Per-item score file of an optimizer run (split: heldout | fresh)."""
    return DATA / ds / "runs" / m / f"{split}.npz"


def ref_file(ds, which, split):
    """Reference score file: which = names | oneline."""
    return DATA / ds / "scores" / which / f"{split}.npz"


def transfer_file(tgt, ds, s):
    return DATA / ds / "scores" / "transfer" / tgt / f"{s}.npz"


def correct_on(f, gold_map, idx):
    """Correctness on the item list idx (in that order); refused (-inf / nan rows) count as not ok."""
    z = np.load(f)
    pos = {int(i): k for k, i in enumerate(z["idx"])}
    Z = z["z"]
    out, ok = [], []
    for i in idx:
        row = Z[pos[int(i)]]
        good = np.isfinite(row).any()
        ok.append(bool(good))
        out.append(bool(good and np.nan_to_num(row, nan=-1e9, neginf=-1e9).argmax() == gold_map[int(i)]))
    return np.array(out), np.array(ok)


def probs_on(f, idx):
    """Softmax probabilities on the item list idx (rows of -inf / nan become uniform-free zeros)."""
    z = np.load(f)
    pos = {int(i): k for k, i in enumerate(z["idx"])}
    Z = np.nan_to_num(z["z"][[pos[int(i)] for i in idx]], nan=-1e9, neginf=-1e9)
    Z = Z - Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)


def mpl_style(size):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    fam = next((f for f in ("Arial", "Liberation Sans", "Helvetica") if f in have), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": fam, "font.size": size, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.edgecolor": "#E6E6E6", "axes.linewidth": 0.6, "xtick.color": "#5C5C5C", "ytick.color": "#1A1A1A",
        "xtick.major.size": 0, "ytick.major.size": 0,
    })
