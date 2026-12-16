"""Convert your own option set and labelled requests into this repository's dataset format (decision_opt/data.py).

  python make_dataset.py --options options.json --requests requests.jsonl --key myrouter --out <data folder>
         [--label "My router"] [--request "customer's message"] [--domain "routes each ... to exactly one of N ..."]
         [--train-per-option 5] [--val 300] [--fresh 0] [--seed 20261225] [--allow-missing] [--force]

options.json   {"instruction": "...", "options": {"<name>": "<one-line description>", ...}}
               or {"instruction": "...", "options": [{"name": "...", "description": "..."}, ...]}
requests       .jsonl, one {"text": "...", "label": "<option name>"} per line, or .csv with columns text,label

Writes <out>/<key>/ with dataset.json, splits.json, oneline.json and items.local.json (your request texts: keep that
file private; the repository's .gitignore already ignores data/*/items.local.json). Point DOPT_DATA at <out> and every
adapter accepts --ds <key>. The split is made once, here, with a fixed seed: per option, up to --train-per-option
items go to training (at least one item of each option stays out of training); from the rest, --val items go to
validation, --fresh to a second test set, and everything else is the held-out test set.

Stdlib only; nothing is sent anywhere. Prints a JSON summary with warnings and a cost estimate per decision call.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

PAPER_DATASETS = {"mtop", "b77", "clinc", "massive", "metatool"}
MAX_OPTIONS = 255            # decision_opt/decision_model.py
MAXW, INSTR_MAXW = 30, 150   # decision_opt/core.py (the rules check only text an optimizer changed)
JEV_USD_PER_M_IN = 0.042     # decision_opt/decision_model.py, MODELS["jev"]


def sha_list(xs) -> str:                                     # as decision_opt/rebuild.py
    return hashlib.sha256(json.dumps(xs, ensure_ascii=False).encode("utf-8")).hexdigest()


def est_tokens(text: str) -> int:                            # as decision_opt/decision_model.est_tokens
    return max(1, math.ceil(len(text) / 4))


def clean(s) -> str:
    return " ".join(str(s or "").split())


def read_options(p: Path):
    o = json.loads(p.read_text(encoding="utf-8"))
    opts = o.get("options")
    if isinstance(opts, dict):
        pairs = list(opts.items())
    elif isinstance(opts, list):
        pairs = [(x.get("name"), x.get("description", "")) for x in opts]
    else:
        raise SystemExit(f"{p}: needs an 'options' object or list")
    return clean(o.get("instruction")), [(clean(n), clean(d)) for n, d in pairs]


def read_requests(p: Path):
    if p.suffix.lower() == ".csv":
        with open(p, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if rows and not {"text", "label"} <= set(rows[0]):
        raise SystemExit(f"{p}: each row needs 'text' and 'label'")
    return [(clean(r["text"]), clean(r["label"])) for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--options", required=True, type=Path)
    ap.add_argument("--requests", required=True, type=Path)
    ap.add_argument("--key", required=True, help="dataset key, used as --ds (lower-case letters, digits, _ or -)")
    ap.add_argument("--out", required=True, type=Path, help="data folder (DOPT_DATA); <out>/<key>/ is written")
    ap.add_argument("--label", help="display name of the option set (default: the key)")
    ap.add_argument("--request", default="user's request", help="what one request is, used in ReAPO/FAPO prompts")
    ap.add_argument("--domain", help="verb phrase completing 'A decision model ...' in the optimizer prompts")
    ap.add_argument("--train-per-option", type=int, default=5)
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--fresh", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--allow-missing", action="store_true", help="allow options without a description (names only)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing <out>/<key>/")
    a = ap.parse_args()

    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", a.key) or a.key in PAPER_DATASETS:
        raise SystemExit(f"--key {a.key!r}: use lower-case letters, digits, _ or -, and not a paper dataset name")
    a.out = a.out.resolve()
    folder = a.out / a.key
    if folder.exists() and not a.force:
        raise SystemExit(f"{folder} exists; the split is made once. Use --force only if nothing was scored on it yet.")
    instr, pairs = read_options(a.options)
    names = [n for n, _ in pairs]
    errors, warnings = [], []
    if not instr:
        errors.append("the instruction is empty")
    elif len(instr.split()) > INSTR_MAXW:
        warnings.append(f"instruction has {len(instr.split())} words (optimizers keep edits to {INSTR_MAXW})")
    if not names or any(not n for n in names):
        errors.append("every option needs a non-empty name")
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        errors.append(f"duplicate option names: {dup[:10]}")
    if len(names) > MAX_OPTIONS:
        errors.append(f"{len(names)} options; the client sends at most {MAX_OPTIONS} per request")
    missing = [n for n, d in pairs if not d]
    if missing and not a.allow_missing:
        errors.append(f"{len(missing)} options have no description (write one sentence each first): {missing[:10]}")
    long_ = [n for n, d in pairs if len(d.split()) > MAXW]
    if long_:
        warnings.append(f"{len(long_)} descriptions exceed {MAXW} words (edited ones must not): {long_[:10]}")

    rows = read_requests(a.requests)
    index = {n: k for k, n in enumerate(names)}
    unknown = sorted({lab for _, lab in rows if lab not in index})
    if unknown:
        errors.append(f"{len(unknown)} request labels are not option names: {unknown[:10]}")
    if errors:
        raise SystemExit("cannot build the dataset:\n  " + "\n  ".join(errors))

    # de-duplicate as decision_opt/rebuild.py does for MASSIVE and MetaTool: drop texts with conflicting labels, keep
    # the first of exact duplicates
    labels_of = {}
    for t, lab in rows:
        labels_of.setdefault(t.lower(), set()).add(lab)
    seen, texts, gold, n_empty, n_conflict, n_dup = set(), [], [], 0, 0, 0
    for t, lab in rows:
        if not t:
            n_empty += 1
        elif len(labels_of[t.lower()]) > 1:
            n_conflict += 1
        elif t.lower() in seen:
            n_dup += 1
        else:
            seen.add(t.lower())
            texts.append(t)
            gold.append(index[lab])
    for what, n in (("empty requests", n_empty), ("requests with conflicting labels", n_conflict),
                    ("exact duplicates", n_dup)):
        if n:
            warnings.append(f"dropped {n} {what}")

    rng = random.Random(a.seed)
    by_opt = {k: [] for k in range(len(names))}
    for i, g in enumerate(gold):
        by_opt[g].append(i)
    train, rest = [], []
    for k, ids in by_opt.items():
        rng.shuffle(ids)
        take = min(a.train_per_option, max(0, len(ids) - 1))
        train += ids[:take]
        rest += ids[take:]
    empty = [names[k] for k, ids in by_opt.items() if not ids]
    thin = [names[k] for k, ids in by_opt.items() if 0 < len(ids) <= a.train_per_option]
    if empty:
        warnings.append(f"{len(empty)} options have no labelled request (never trained or tested): {empty[:10]}")
    if thin:
        warnings.append(f"{len(thin)} options have fewer than {a.train_per_option + 1} requests: {thin[:10]}")
    rng.shuffle(rest)
    n_val = min(a.val, len(rest) // 3)
    if n_val < a.val:
        warnings.append(f"validation cut to {n_val} items so that a test set remains")
    val, fresh = rest[:n_val], rest[n_val:n_val + a.fresh]
    held = rest[n_val + a.fresh:]
    if not held:
        raise SystemExit("no items left for the held-out test set; add labelled requests or lower --val / --fresh")
    if len(train) < 64:
        warnings.append(f"only {len(train)} training items: ProTeGi samples 64 per step and GEPA, GEPA-2026, TextGrad "
                        "and Trace 20 (decision_opt/core.py MB_STEP); raise --train-per-option")
    if len(val) < 35:
        warnings.append(f"only {len(val)} validation items: MIPROv2 uses 35-item validation minibatches")
    if len(held) < 300:
        warnings.append(f"held-out set has only {len(held)} items: a gain of a few points will not be significant")

    label = a.label or a.key
    domain = a.domain or f"routes each {a.request} to exactly one of {len(names)} {label} options"
    salt = random.Random(a.seed + 1).getrandbits(32)
    card = {"key": a.key, "label": label, "n_options": len(names), "names": names, "instruction": instr,
            "domain": domain, "request": a.request, "seed_salt": salt,
            "shuffle": "per item i: numpy.random.default_rng(i * 100003 + seed_salt).permutation(n_options)",
            "item_table": {"n": len(texts), "sha256_texts": sha_list(texts), "sha256_gold": sha_list(gold)}}
    listed = sorted(train + val + held + fresh)
    splits = {"train": sorted(train), "val": sorted(val), "heldout": sorted(held), "fresh": sorted(fresh),
              "gold": {str(i): gold[i] for i in listed}}
    folder.mkdir(parents=True, exist_ok=True)
    for fname, obj in (("dataset.json", card), ("splits.json", splits), ("oneline.json", dict(pairs)),
                       ("items.local.json", {"texts": texts, "gold": gold})):
        (folder / fname).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")

    opt_tok = sum(est_tokens(f"{n}: {d}" if d else n) + 8 for n, d in pairs)
    per_call = (sum(est_tokens(t) for t in texts) / len(texts) + est_tokens(instr) + opt_tok) * JEV_USD_PER_M_IN / 1e6
    out = {"ok": True, "folder": str(folder), "options": len(names), "items": len(texts),
           "train": len(train), "val": len(val), "heldout": len(held), "fresh": len(fresh),
           "est_usd_per_call_at_jev_price": round(per_call, 6),
           "est_usd_one_pass": {"val": round(per_call * len(val), 4), "heldout": round(per_call * len(held), 4)},
           "warnings": warnings,
           "next": f"set DOPT_DATA={a.out} and pass --ds {a.key}"}
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
