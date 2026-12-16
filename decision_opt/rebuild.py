"""Rebuild the request texts of a dataset from its public release, then check them against data/<ds>/dataset.json.

The repository ships item ids, gold labels and scores, not request texts. This script reads the public files, applies
the study's preparation (filtering, de-duplication, split order), and writes data/<ds>/items.local.json (ignored by
git). It stops if the rebuilt table does not match the hashes recorded when the study ran.

  python -m decision_opt.rebuild --ds b77                 # looks in the Hugging Face hub cache
  python -m decision_opt.rebuild --ds metatool --src <folder with all_clean_data.csv>
  python -m decision_opt.rebuild --ds massive --locales   # also the Swahili / Amharic texts (cross-lingual test)

Sources (download them first, e.g. `huggingface-cli download <id> --repo-type dataset --revision <rev>`):
  mtop      tasksource/mtop @ 9fa95557ba2809ad05943880eee5231b4f2463fb (train/validation/test.parquet, en_XX rows)
  b77       PolyAI/banking77 @ 1846984189f2bc0ac51c6fc3a600fa9e1714e0c6 (data/train|test-00000-of-00001.parquet)
  clinc     clinc/clinc_oos @ 155b9c710419136e17307b80d0a13e68cd46b4ec, config "plus" (plus/*.parquet)
  massive   SetFit/amazon_massive_intent_en-US @ f7672a018e8ceb37fc0184dcfbb7e665155ffea6 (train|validation|test.jsonl)
            locales: SetFit/amazon_massive_intent_sw-KE @ 04cfa3a5cda0234b5bc4ce7e2392e3bb7c3d8f53,
                     SetFit/amazon_massive_intent_am-ET @ 97c4f5c472be220f90c7d889c2a19d982f09c507
  metatool  github.com/HowieHwong/MetaTool, dataset/data/all_clean_data.csv (columns Query, Tool)
Needs pyarrow for the parquet files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import data

HF = {"mtop": ("tasksource/mtop", "9fa95557ba2809ad05943880eee5231b4f2463fb"),
      "b77": ("PolyAI/banking77", "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"),
      "clinc": ("clinc/clinc_oos", "155b9c710419136e17307b80d0a13e68cd46b4ec"),
      "massive": ("SetFit/amazon_massive_intent_en-US", "f7672a018e8ceb37fc0184dcfbb7e665155ffea6"),
      "sw-KE": ("SetFit/amazon_massive_intent_sw-KE", "04cfa3a5cda0234b5bc4ce7e2392e3bb7c3d8f53"),
      "am-ET": ("SetFit/amazon_massive_intent_am-ET", "97c4f5c472be220f90c7d889c2a19d982f09c507")}


def hub_dir(key: str) -> Path:
    repo, rev = HF[key]
    root = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    return root / ("datasets--" + repo.replace("/", "--")) / "snapshots" / rev


def sha_list(xs) -> str:
    return hashlib.sha256(json.dumps(xs, ensure_ascii=False).encode("utf-8")).hexdigest()


def norm(t):
    return " ".join(str(t).lower().split())


def parquet(p: Path, cols=None):
    import pyarrow.parquet as pq
    return pq.read_table(p, columns=cols)


def jsonl(p: Path):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


# ------------------------------------------------------------------------------------------------ per dataset
def build_mtop(src: Path) -> dict:
    def rows(split):
        t = parquet(src / f"{split}.parquet", ["question", "intent", "lang"]).to_pydict()
        return [(q, i) for q, i, lang in zip(t["question"], t["intent"], t["lang"]) if lang == "en_XX"]
    train, dev, test = rows("train"), rows("validation"), rows("test")
    raw = sorted(set(i for _, i in train))
    rm = {r: k for k, r in enumerate(raw)}
    fresh = [(q, rm[i]) for q, i in test if i in rm]
    return {"texts": [q for q, _ in dev], "gold": [rm[i] for _, i in dev],
            "fresh_texts": [q for q, _ in fresh], "fresh_gold": [g for _, g in fresh]}


def build_b77(src: Path) -> dict:
    tr = parquet(src / "data" / "train-00000-of-00001.parquet").to_pydict()
    te = parquet(src / "data" / "test-00000-of-00001.parquet").to_pydict()
    return {"texts": list(tr["text"]) + list(te["text"]), "gold": [int(x) for x in tr["label"]] + [int(x) for x in te["label"]]}


def build_clinc(src: Path) -> dict:
    t0 = parquet(src / "plus" / "train-00000-of-00001.parquet")
    feat = json.loads(t0.schema.metadata[b"huggingface"])["info"]["features"]["intent"]["names"]
    raw = [n for n in feat if n != "oos"]
    rm = {feat.index(r): k for k, r in enumerate(raw)}
    rows = []
    for part in ("train", "validation", "test"):
        t = parquet(src / "plus" / f"{part}-00000-of-00001.parquet").to_pydict()
        rows += [(x, rm.get(int(y), -1)) for x, y in zip(t["text"], t["intent"])]
    return {"texts": [" ".join(x.split()) for x, _ in rows], "gold": [g for _, g in rows]}


def dedupe_split(rows, key):
    """The study's preparation for MASSIVE and MetaTool: drop texts with conflicting labels, keep the first of exact
    duplicates (case/space-normalised); MetaTool has no split, so unique queries are permuted (rng 20261230) into
    1,200 validation, 2,000 test and the rest train; rows are then ordered train | validation | test."""
    labels = defaultdict(set)
    for t, y, _, _ in rows:
        labels[norm(t)].add(y)
    seen, keep = set(), []
    for r in rows:
        k = norm(r[0])
        if len(labels[k]) > 1 or k in seen:
            continue
        seen.add(k)
        keep.append(r)
    if key == "metatool":
        perm = np.random.default_rng(20261230).permutation(len(keep))
        part = {int(j): ("validation" if r < 1200 else "test" if r < 3200 else "train") for r, j in enumerate(perm)}
        keep = [(t, y, part[j], i) for j, (t, y, _, i) in enumerate(keep)]
    order = {"train": 0, "validation": 1, "test": 2}
    keep.sort(key=lambda r: order[r[2]])
    names = sorted({y for _, y, p, _ in keep if p == "train"})
    nm = {n: k for k, n in enumerate(names)}
    return keep, names, nm


def build_massive(src: Path) -> dict:
    rows = []
    for part in ("train", "validation", "test"):
        rows += [(r["text"], r["label_text"].replace("_", " "), part, str(r["id"])) for r in jsonl(src / f"{part}.jsonl")]
    keep, names, nm = dedupe_split(rows, "massive")
    return {"texts": [" ".join(t.split()) for t, _, _, _ in keep], "gold": [nm.get(y, -1) for _, y, _, _ in keep],
            "massive_id": [i for _, _, _, i in keep], "names": names}


def build_metatool(src: Path) -> dict:
    f = src / "all_clean_data.csv" if src.is_dir() else src
    with open(f, encoding="utf-8", newline="") as fh:
        rows = [(r["Query"], r["Tool"], None, None) for r in csv.DictReader(fh)]
    keep, names, nm = dedupe_split(rows, "metatool")
    return {"texts": [" ".join(t.split()) for t, _, _, _ in keep], "gold": [nm.get(y, -1) for _, y, _, _ in keep],
            "names": names}


def locale_texts(loc: str, src: Path, held_ids: dict) -> dict:
    """MASSIVE held-out items in another locale, aligned by the MASSIVE id within the test split."""
    by = {str(r["id"]): " ".join(r["text"].split()) for r in jsonl(src / "test.jsonl")}
    return {i: by[mid] for i, mid in held_ids.items()}


BUILD = {"mtop": build_mtop, "b77": build_b77, "clinc": build_clinc, "massive": build_massive,
         "metatool": build_metatool}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=data.PAPER_DATASETS)
    ap.add_argument("--src", help="folder with the public files (default: the Hugging Face hub cache)")
    ap.add_argument("--locales", action="store_true", help="MASSIVE: also the sw-KE / am-ET held-out texts")
    ap.add_argument("--check-only", action="store_true", help="verify the hashes, write nothing")
    a = ap.parse_args()
    if a.ds == "metatool" and not a.src:
        raise SystemExit("MetaTool is not on the Hugging Face hub: pass --src <folder with all_clean_data.csv>")
    src = Path(a.src) if a.src else hub_dir(a.ds)
    if not src.exists():
        repo, rev = HF.get(a.ds, ("", ""))
        raise SystemExit(f"{src} not found. Download it first, e.g.\n  huggingface-cli download {repo} --repo-type "
                         f"dataset --revision {rev}")
    out = BUILD[a.ds](src)
    card = data.jread(data.DATA / a.ds / "dataset.json")
    if "names" in out:
        assert out.pop("names") == card["names"], "option names differ from dataset.json"
    checks = {"texts": (sha_list(out["texts"]), card["item_table"]["sha256_texts"]),
              "gold": (sha_list(out["gold"]), card["item_table"]["sha256_gold"])}
    if "fresh_table" in card:
        checks["fresh_texts"] = (sha_list(out["fresh_texts"]), card["fresh_table"]["sha256_texts"])
        checks["fresh_gold"] = (sha_list(out["fresh_gold"]), card["fresh_table"]["sha256_gold"])
    bad = [k for k, (got, want) in checks.items() if got != want]
    print(json.dumps({"ds": a.ds, "n": len(out["texts"]), "match": not bad, "mismatch": bad}))
    if bad:
        raise SystemExit("the rebuilt table does not match the study's hashes; check the source files and revision")
    if a.locales:
        assert a.ds == "massive", "--locales is for MASSIVE only"
        sp = data.jread(data.DATA / "massive" / "splits.json")
        out["locale_texts"] = {loc: locale_texts(loc, hub_dir(loc), sp["massive_id_heldout"]) for loc in ("sw-KE", "am-ET")}
    out.pop("massive_id", None)
    if not a.check_only:
        f = data.items_file(a.ds)
        f.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {f.relative_to(data.REPO) if f.is_relative_to(data.REPO) else f}")


if __name__ == "__main__":
    main()
