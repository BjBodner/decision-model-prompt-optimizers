"""Datasets, splits and one-line descriptions, read from data/<ds>/.

  data/<ds>/dataset.json   option names, base instruction, task wording, shuffle salt, item-table hashes
  data/<ds>/splits.json    item ids: train (500), val (300), heldout (1,000; MTOP 1,035), fresh (1,000), gold labels
  data/<ds>/oneline.json   the one-line description of every option (the start of every optimizer)
  data/<ds>/items.local.json   request texts, NOT shipped: build it with `python -m decision_opt.rebuild --ds <ds>`

Item ids index the dataset's item table, which `decision_opt.rebuild` rebuilds from the public dataset and checks
against the hashes in dataset.json. MTOP's fresh set indexes a second table (the MTOP English test split).

In dry mode (DOPT_DRY=1) a missing items.local.json is replaced by placeholder texts ("placeholder request 123"), so
every adapter can be tested without the request texts.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DOPT_DATA", REPO / "data"))
PAPER_DATASETS = ["mtop", "b77", "clinc", "massive", "metatool"]
# Your own datasets: any other folder under DATA with a dataset.json (see skills/optimize-decision-descriptions).
DATASETS = PAPER_DATASETS + sorted({f.parent.name for f in DATA.glob("*/dataset.json")} - set(PAPER_DATASETS))


def dry() -> bool:
    return os.environ.get("DOPT_DRY") == "1"


def jread(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def items_file(ds: str) -> Path:
    return DATA / ds / "items.local.json"


def _seed_fn(salt: int, offset: int = 0):
    return lambda i: (int(i) + offset) * 100003 + salt


def _table(ds, card, sp, which):
    """(texts, gold) for the main table ('main') or MTOP's fresh table ('fresh')."""
    n = card["item_table" if which == "main" else "fresh_table"]["n"]
    gold_map = sp["gold" if which == "main" else "fresh_gold"]
    f = items_file(ds)
    if f.exists():
        it = jread(f)
        t = it["texts" if which == "main" else "fresh_texts"]
        g = it["gold" if which == "main" else "fresh_gold"]
        assert len(t) == n, f"{f}: {len(t)} items, expected {n}; rebuild it"
        return t, g
    if not dry():
        raise SystemExit(f"{f} is missing. Build it from the public dataset: python -m decision_opt.rebuild --ds {ds} "
                         "(or set DOPT_DRY=1 for a dry run with placeholder texts)")
    gold = [-1] * n
    for i, g in gold_map.items():
        gold[int(i)] = int(g)
    return [f"placeholder request {i}" for i in range(n)], gold


def load(ds: str) -> dict:
    """Everything an adapter needs for one dataset (the same keys the study's harness used)."""
    card, sp = jread(DATA / ds / "dataset.json"), jread(DATA / ds / "splits.json")
    texts, gold = _table(ds, card, sp, "main")
    return dict(key=ds, label=card["label"], names=list(card["names"]), texts=texts, gold=gold,
                instr=card["instruction"], domain=card["domain"], seed_fn=_seed_fn(card["seed_salt"]),
                train=[int(i) for i in sp["train"]], val=[int(i) for i in sp["val"]],
                held=[int(i) for i in sp["heldout"]], n=len(card["names"]))


def fresh_items(ds: str) -> tuple[dict, list[int]]:
    """(dataset view whose texts/gold/seed cover the fresh items, fresh item ids). MTOP: its English test split."""
    D = load(ds)
    sp = jread(DATA / ds / "splits.json")
    fidx = [int(i) for i in sp["fresh"]]
    if ds != "mtop":
        return D, fidx
    card = jread(DATA / ds / "dataset.json")
    texts, gold = _table(ds, card, sp, "fresh")
    return dict(D, texts=texts, gold=gold, seed_fn=_seed_fn(card["seed_salt"], 100000)), fidx


def oneline(ds: str) -> dict:
    return dict(jread(DATA / ds / "oneline.json"))


def gold_of(ds: str, fresh: bool = False) -> dict[int, int]:
    """Gold option index per item id, from splits.json (no texts needed). Used by the paper scripts."""
    sp = jread(DATA / ds / "splits.json")
    m = sp["fresh_gold"] if (fresh and ds == "mtop") else sp["gold"]
    return {int(i): int(g) for i, g in m.items()}
