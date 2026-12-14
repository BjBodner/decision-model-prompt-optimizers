"""Eval runner of the {{TENANT}} tenant: FAPO's eval step, backed by the study's scorer (decision_opt.score).

  python tenants/{{TENANT}}/code/run_eval.py --variant <variant.md> --split train|val
  python tenants/{{TENANT}}/code/run_eval.py --config tenants/{{TENANT}}/configs/<config>.json
  python tenants/{{TENANT}}/code/run_eval.py --status

It parses the variant (docs/prompt-contract.md), writes the candidate as cand.json, calls
`python -m decision_opt.score train|val --fw fapo --cand cand.json` with the study's python, and writes a FAPO-style run bundle:
run_config.json, summary.md and, for train, results.jsonl (one row per request: case_id, composite_score,
output_text, step_outputs, score_breakdown, expected, context) plus attribution.json from FAPO's rule-based
step attribution (src/hephaestus/analysis/step_attribution.py). Val returns accuracy only. Every eval is appended
to evals/ledger.jsonl, which also enforces the variant budget; evals/STOP blocks further evals once the variant or
search budget is exhausted. Evals are serialized with a lock file. Standard library only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

TEN = Path(__file__).resolve().parents[1]
ROOT = TEN.parents[1]
EV = TEN / "evals"
LEDGER = EV / "ledger.jsonl"
STOP = EV / "STOP"
LOCK = EV / ".lock"
S = json.loads((TEN / "code" / "eval_settings.json").read_text(encoding="utf-8"))


def out(obj, code=0):
    print(json.dumps(obj, ensure_ascii=False, indent=1))
    sys.exit(code)


def rel(p):
    try:
        return Path(p).resolve().relative_to(TEN).as_posix()
    except ValueError:
        return str(p)


def parse_variant(path):
    """Variant file -> (candidate dict, list of problems)."""
    names = S["names"]
    sec, instr, desc, bad = None, [], {}, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("<!--"):
            continue
        low = s.lower()
        if low.startswith("## instruction"):
            sec = "i"
            continue
        if low.startswith("## options"):
            sec = "o"
            continue
        if sec == "i":
            instr.append(s)
        elif sec == "o":
            if not s.startswith("- ") or ": " not in s:
                bad.append(f"not an option line: {s[:80]!r}")
                continue
            name, d = s[2:].split(": ", 1)
            name = name.strip()
            if name in desc:
                bad.append(f"option listed twice: {name!r}")
            desc[name] = " ".join(d.split())
        else:
            bad.append(f"text outside the two sections: {s[:80]!r}")
    if not instr:
        bad.append("missing '## Instruction' section or empty instruction")
    miss = [n for n in names if n not in desc]
    unk = [n for n in desc if n not in set(names)]
    if miss:
        bad.append(f"{len(miss)} options missing, e.g. {miss[:3]}")
    if unk:
        bad.append(f"unknown option names (names must match variant-001 exactly): {unk[:3]}")
    cand = {"instruction": " ".join(" ".join(instr).split()), "descriptions": {n: desc.get(n, "") for n in names}}
    return cand, bad


def sha(cand):
    return hashlib.sha256(json.dumps(cand, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def ledger():
    if not LEDGER.exists():
        return []
    return [json.loads(x) for x in LEDGER.read_text(encoding="utf-8").splitlines() if x.strip()]


def append(rec):
    EV.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def state(L=None):
    """Current best (highest val accuracy, earliest on ties), variants used, last known budget."""
    L = ledger() if L is None else L
    ok = [r for r in L if r.get("ok")]
    vals = [r for r in ok if r["split"] == "val"]
    best = None
    for r in vals:
        if best is None or r["accuracy"] > best["accuracy"]:
            best = r
    best_train = None
    if best:
        tr = [r for r in ok if r["split"] == "train" and r["sha"] == best["sha"]]
        best_train = tr[-1]["accuracy"] if tr else None
    base = S.get("baseline_sha")
    used = len({r["sha"] for r in ok if r["split"] == "train" and r["sha"] != base})
    left = [r["search_usd_left"] for r in L if r.get("search_usd_left") is not None]
    return {"current_best": None if best is None else {"variant": best["variant"], "val_accuracy": best["accuracy"],
                                                      "train_accuracy": best_train},
            "variants_used": used, "variants_left": max(0, S["max_variants"] - used),
            "search_usd_left": left[-1] if left else None, "stopped": STOP.read_text().strip() if STOP.exists() else ""}


def lock():
    EV.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return
        except FileExistsError:
            if time.time() - LOCK.stat().st_mtime > 3 * 3600:
                LOCK.unlink(missing_ok=True)
            elif time.time() - t0 > 3600:
                out({"ok": False, "why": "another eval holds the lock for over an hour"}, 1)
            time.sleep(5)


def score(cmd, cand_path, split):
    args = [S["scorer_python"], "-m", "decision_opt.score", cmd, "--ds", S["ds"], "--fw", S["fw"], "--cand",
            str(cand_path)]
    if split == "train" and S.get("train_n"):
        args += ["--n", str(S["train_n"]), "--seed", str(S.get("train_seed", 0))]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=S["repo"])
    p = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", timeout=3 * 3600, cwd=S["repo"],
                       env=env)
    lines = [x for x in p.stdout.splitlines() if x.strip().startswith("{")]
    if p.returncode != 0 or not lines:
        return {"ok": False, "why": f"scorer failed (exit {p.returncode}): {(p.stderr or p.stdout)[-600:]}",
                "scorer_error": True}
    return json.loads(lines[-1])


def train_bundle(run, res, cases):
    rows = []
    for cid, v in res["per_item"].items():
        c = cases[str(cid)]
        gold, pred = c["expected"]["label"], v["pred"]
        rows.append({"case_id": str(cid), "task_type": "intent_choice", "execution_status": "success",
                     "composite_score": 100.0 if pred == gold else 0.0, "output_text": pred,
                     "step_outputs": {"decide": pred}, "score_breakdown": {"p_gold": v["p_gold"]},
                     "expected": {"label": gold}, "context": {"request": c["context"]["request"]}})
    with open(run / "results.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    att = {}
    try:
        sys.path.insert(0, str(ROOT))
        from src.hephaestus.analysis.step_attribution import attribute_failures, summarize
        a = attribute_failures(run / "results.jsonl")
        att = {"summary": summarize(a), "by_step": a}
    except Exception as e:                                       # attribution is advisory; keep the eval
        att = {"error": repr(e)}
    (run / "attribution.json").write_text(json.dumps(att, indent=1), encoding="utf-8")
    md = [f"# Train eval: {res['variant']}", "",
          f"- accuracy: {100 * res['accuracy']:.2f}% on {res['n']} train requests "
          f"({len(res['errors'])} misrouted); mean p(gold) {res['mean_p_gold']:.3f}",
          f"- attribution: {json.dumps(att.get('summary', att))}", "",
          "## Top confused pairs (gold -> chosen)", "", "| gold | chosen | count |", "|---|---|---|"]
    md += [f"| {p['gold']} | {p['chosen']} | {p['count']} |" for p in res["top_confused_pairs"]]
    md += ["", "## Misrouted training requests", "", "| id | request | gold | chosen | p(gold) |", "|---|---|---|---|---|"]
    for e in sorted(res["errors"], key=lambda e: (e["gold"], e["chosen"])):
        req = e["request"].replace("|", "/").replace("\n", " ")
        md.append(f"| {e['id']} | {req} | {e['gold']} | {e['chosen']} | {e['p_gold']} |")
    (run / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant")
    ap.add_argument("--split", choices=["train", "val"])
    ap.add_argument("--config")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.status:
        out({"ok": True} | state())
    if a.config:
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        a.variant = cfg["chain"]["config"]["prompt_paths"]["decide"]
        a.split = a.split or cfg.get("split")
    if not a.variant or a.split not in ("train", "val"):
        out({"ok": False, "why": "give --variant and --split train|val, or --config"}, 2)
    vp = Path(a.variant)
    if not vp.is_absolute() and not vp.exists():
        vp = ROOT / a.variant
    if not vp.exists():
        out({"ok": False, "why": f"no such variant file: {a.variant}"}, 2)
    vp = vp.resolve()
    if vp.parent != (TEN / "prompts" / "modules" / "decide").resolve() or not vp.name.startswith("variant-"):
        out({"ok": False, "why": "variants must live in prompts/modules/decide/variant-NNN.md"}, 2)
    cand, bad = parse_variant(vp)
    if bad:
        out({"ok": False, "variant": rel(vp), "why": "variant does not follow docs/prompt-contract.md: "
             + "; ".join(bad)}, 2)
    h = sha(cand)
    lock()
    try:
        L = ledger()
        st = state(L)
        if STOP.exists():
            out({"ok": False, "why": f"budget exhausted, no more evals: {st['stopped']}"} | st, 3)
        same_path = [r for r in L if r["variant"] == rel(vp) and r.get("sha") and r["sha"] != h]
        if same_path:
            out({"ok": False, "why": "this variant file was edited after it was evaluated; variants are immutable, "
                 "clone it to a new variant number instead"}, 2)
        seen = {r["sha"] for r in L if r.get("ok") and r["split"] == "train"}
        if a.split == "train" and h not in seen and h != S.get("baseline_sha") and st["variants_left"] <= 0:
            STOP.write_text(f"variant budget ({S['max_variants']}) used up")
            out({"ok": False, "why": f"variant budget ({S['max_variants']}) used up"} | state(), 3)
        n_items = (S.get("train_n") or S["n_train"]) if a.split == "train" else S["n_val"]
        if st["search_usd_left"] is not None and st["search_usd_left"] < n_items * S["usd_per_call_est"]:
            STOP.write_text(f"search budget nearly exhausted (${st['search_usd_left']:.3f} left)")
            out({"ok": False, "why": STOP.read_text()} | state(), 3)
        k = 1
        while (EV / a.split / f"{vp.stem}-{a.split}-{k}").exists():
            k += 1
        run = EV / a.split / f"{vp.stem}-{a.split}-{k}"
        run.mkdir(parents=True)
        (run / "cand.json").write_text(json.dumps(cand, indent=1, ensure_ascii=False), encoding="utf-8")
        (run / "run_config.json").write_text(json.dumps({"variant": rel(vp), "split": a.split, "sha": h,
                                                         "train_n": S.get("train_n") if a.split == "train" else None,
                                                         "dry": os.environ.get("DOPT_DRY") == "1"}, indent=1))
        t0 = time.time()
        res = score(a.split, run / "cand.json", a.split)
        res["variant"] = rel(vp)
        rec = {"t": dt.datetime.now().isoformat(timespec="seconds"), "variant": rel(vp), "sha": h, "split": a.split,
               "ok": bool(res.get("ok")), "n": res.get("n"), "accuracy": res.get("accuracy"),
               "why": res.get("why", ""), "search_usd_used": res.get("search_usd_used"),
               "search_usd_left": res.get("search_usd_left"), "secs": round(time.time() - t0, 1),
               "run_dir": rel(run)}
        if a.split == "train" and res.get("ok"):
            rec["mean_p_gold"] = res.get("mean_p_gold")
        append(rec)
        if res.get("budget_exhausted"):
            STOP.write_text("search budget exhausted")
        if not res.get("ok"):
            (run / "summary.md").write_text(f"# {a.split} eval rejected: {rel(vp)}\n\n{res.get('why')}\n",
                                            encoding="utf-8")
            out({"ok": False, "variant": rel(vp), "split": a.split, "why": res.get("why"), "run_dir": rel(run)}
                | state(), 1)
        prev_best = st["current_best"]
        msg = {"ok": True, "variant": rel(vp), "split": a.split, "n": res["n"],
               "accuracy": res["accuracy"], "run_dir": rel(run), "summary": rel(run / "summary.md")}
        if a.split == "train":
            cases = {}
            for line in (TEN / "datasets" / "train.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    c = json.loads(line)
                    cases[c["case_id"]] = c
            train_bundle(run, res, cases)
            msg |= {"misrouted": len(res["errors"]), "results": rel(run / "results.jsonl"),
                    "attribution": rel(run / "attribution.json"), "top_confused_pairs": res["top_confused_pairs"][:5]}
            if prev_best and prev_best["train_accuracy"] is not None:
                passed = res["accuracy"] >= prev_best["train_accuracy"]
                msg["train_screen"] = (f"{'pass' if passed else 'fail'}: train {res['accuracy']:.4f} vs current best "
                                       f"{prev_best['train_accuracy']:.4f}")
        else:
            (run / "summary.md").write_text(f"# Val eval: {rel(vp)}\n\n- accuracy: {100 * res['accuracy']:.2f}% on "
                                            f"{res['n']} val requests (aggregate only)\n", encoding="utf-8")
            if prev_best:
                better = res["accuracy"] > prev_best["val_accuracy"]
                msg["acceptance"] = (f"{'accept' if better else 'reject'}: val {res['accuracy']:.4f} vs current best "
                                     f"{prev_best['val_accuracy']:.4f} ({prev_best['variant']})")
        out(msg | state())
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
