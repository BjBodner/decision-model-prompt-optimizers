"""EvoPrompt (Guo et al., ICLR 2024, arXiv 2309.08532) through the `promptolution` library, with Jev 1.14.

LLM-implemented evolutionary operators over a population of prompts; GA (roulette-wheel parents, crossover +
mutation) and DE (difference of two prompts, mutated, crossed with the current best and the slot's own prompt).

Library. promptolution 2.3.0 (Apache-2.0; https://github.com/automl/promptolution, tag v2.3.0, commit
cd22002233d2829da1a1aadb425a4d8305f3dc65), installed in its own environment. Used unchanged: `EvoPromptDE` /
`EvoPromptGA` (their `_step`, selection, replacement and their default meta-prompt templates EVOPROMPT_DE_TEMPLATE_TD /
EVOPROMPT_GA_TEMPLATE_TD), `ClassificationTask` (eval_strategy "full", its prompt/datapoint cache),
`create_prompt_variation` (initial population) and the `FileOutputCallback` trace. Our code is only the glue:
  * `SonnetLLM(BaseLLM)`: the meta-LLM. Each call is Claude Sonnet through headless Claude Code
    (decision_opt.writer.write_raw; the library's "You are a helpful assistant." system prompt is not passed). Up to 5
    calls run in parallel. A call that fails after the writer's retries returns "" (the child then scores 0).
  * `ScorerPredictor(BasePredictor)`: the downstream "LLM" is the decision model. It parses each packed prompt back
    into a candidate and scores it with `python -m decision_opt.score train --ids ...`, run by DOPT_SCORER_PYTHON
    (default: this python) in a subprocess (DOPT_DRY is inherited). It returns the chosen option per item, so the
    task's own accuracy metric applies. Unparseable documents and candidates the scorer rejects (rules) predict
    "__invalid__" for every item, i.e. score 0.
  * One prompt string = the whole candidate, packed as
        INSTRUCTION: <instruction, one line>
        OPTIONS:
        <option name>: <description>        (one line per option, in dataset order, names exactly as given)
    A document parses only if it has the instruction line and every option exactly once (bullets, bold and
    backticks around names are tolerated; any other line fails the parse). Strict on purpose: a dropped line would
    silently fall back to the start text and then propagate through crossover.

Settings (and deviations from the paper's defaults, Appendix B.3 / Table 11: N = 10, T = 10, dev = 200):
  * Variant: DE (default; `--variant ga` available). The paper finds DE better on topic classification, on the
    harder BBH tasks, and when the starting prompts are not of high quality. DE keeps the current best as donor.
  * Population N = 10; generations T = 3 (paper: 10). 3 x 10 = 30 evolution proposals = 30 steps.
  * Initial population: the start set (one-line descriptions + base instruction) plus 9 LLM paraphrases of it.
    The library's PROMPT_VARIATION_TEMPLATE has no task-description slot, so the task description is prepended;
    a paraphrase identical to the start set or to another paraphrase is re-requested once.
  * Repair: every child, initial paraphrases included, is parsed and run through the scorer's `check` (rules only,
    no decision-model call). If it fails, the LLM is asked once more: the same meta-prompt, its own reply, the exact
    violation, and "rewrite only the offending line(s)". If it still fails it scores 0.
  * Fitness: accuracy on a fixed 200-item training subsample (`--n 200 --seed 0`), so every candidate sees the same
    items and repeated prompts are served from the task cache (and repeated requests from the disk cache).
  * Task description (`<task_desc>`, the library's only hook for task context): the decision model's job, the packed
    format, "a document that breaks the format or a rule scores 0", and the text rules.
  * No few-shot examples, and no request text or label is shown to the meta-LLM; EvoPrompt sees scores only.
  * Final pick: every valid member of the final population is scored on the 300 validation items; the best
    validation accuracy wins (ties: dev accuracy). The paper picks by dev score.
  * Stop: after T generations, or when the search cap is reached, or when the remaining search budget cannot cover
    one more generation plus the validation pick. The best population so far is kept.
  * Seeds: numpy and random seeded with 0 (the library uses the global generators).

  python adapters/evoprompt_adapter.py run --ds b77 [--variant de|ga]
  DOPT_DRY=1 python adapters/evoprompt_adapter.py roundtrip --ds b77    # 2 real LLM calls, rules check only
DOPT_DRY=1: random scorer and a stub meta-LLM (no Claude Code calls) unless --llm sonnet is given.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from promptolution.llms.base_llm import BaseLLM
from promptolution.optimizers import EvoPromptDE, EvoPromptGA
from promptolution.predictors.base_predictor import BasePredictor
from promptolution.tasks import ClassificationTask
from promptolution.utils.callbacks import BaseCallback, FileOutputCallback
from promptolution.utils.formatting import extract_from_tag
from promptolution.utils.prompt_creation import create_prompt_variation
from promptolution.utils.templates import PROMPT_VARIATION_TEMPLATE

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from decision_opt import writer as HW                            # noqa: E402  (stdlib only)
from decision_opt.data import DATASETS                           # noqa: E402  (stdlib only)

FW = "evoprompt"
SCORER_PY = os.environ.get("DOPT_SCORER_PYTHON", sys.executable)
RUNS = Path(os.environ.get("DOPT_RUNS", REPO / "runs"))
DS, G = None, None                                               # set by configure()
DRY = os.environ.get("DOPT_DRY") == "1"
POP, GENS, DEV_N, DEV_SEED, SEED = 10, 3, 200, 0, 0
VAL_N = 300
MIN_USD_PER_CALL = 0.15 / 1000
SONNET_WORKERS = 5
INVALID = "__invalid__"
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=str(REPO))   # the scorer prints request texts


def configure(ds):
    global DS, G
    DS, G = ds, RUNS / ds / FW


# ------------------------------------------------------------------------------------------------ scorer bridge
class BudgetStop(Exception):
    pass


def fw2(cmd, *args, cand=None):
    """One `python -m decision_opt.score` call with the scorer's python; returns its JSON (DOPT_DRY is inherited)."""
    argv = [SCORER_PY, "-m", "decision_opt.score", cmd, "--ds", DS, "--fw", FW, *args]
    if cand is not None:
        G.joinpath("cands").mkdir(parents=True, exist_ok=True)
        s = json.dumps(cand, ensure_ascii=False, sort_keys=True)
        f = G / "cands" / f"{hashlib.sha256(s.encode()).hexdigest()[:16]}.json"
        f.write_text(s, encoding="utf-8")
        argv += ["--cand", str(f)]
    r = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", cwd=str(REPO), env=ENV)
    if r.returncode != 0:
        raise BudgetStop(f"scorer {cmd} exited {r.returncode}: {r.stderr.strip()[-500:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def study_context():
    """Rule texts and the task's wording, read from decision_opt with the scorer's python (no API call)."""
    code = ("import json; from decision_opt import core as C; card = C.jread(C.data.DATA / '" + DS + "' / "
            "'dataset.json'); print(json.dumps({'desc': C.RULES_DESC, 'instr': C.RULES_INSTR, 'maxw': C.MAXW, "
            "'imaxw': C.INSTR_MAXW, 'domain': card['domain']}))")
    r = subprocess.run([SCORER_PY, "-c", code], capture_output=True, text=True, encoding="utf-8", cwd=str(REPO),
                       env=ENV, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------------------------------------ packed document
def pack(instr, desc, names):
    return "INSTRUCTION: " + " ".join(instr.split()) + "\nOPTIONS:\n" + "\n".join(f"{n}: {desc[n]}" for n in names)


def unpack(doc, names):
    """Packed document -> (candidate dict, ''), or (None, why)."""
    by_len = sorted(names, key=len, reverse=True)
    instr, desc = None, {}
    for raw in doc.strip().splitlines():
        s = raw.strip().lstrip("-*•>").strip().replace("**", "").replace("`", "").strip()
        if not s:
            continue
        if s.upper().startswith("INSTRUCTION:"):
            if instr is not None:
                return None, "two instruction lines"
            instr = s.split(":", 1)[1].strip()
            continue
        if s.upper().rstrip(":") in ("OPTIONS", "OPTION DESCRIPTIONS"):
            continue
        for n in by_len:
            if s.lower().startswith(n.lower()) and s[len(n):].lstrip().startswith(":"):
                if n in desc:
                    return None, f"option twice: {n}"
                desc[n] = s[len(n):].lstrip()[1:].strip()
                break
        else:
            return None, f"unparsed line: {s[:80]!r}"
    if not instr:
        return None, "no instruction line"
    missing = [n for n in names if n not in desc]
    if missing:
        return None, f"{len(missing)} options missing (e.g. {missing[0]!r})"
    return {"instruction": instr, "descriptions": desc}, ""


def rule_violation(doc, names):
    """'' if the packed document parses and passes the scorer's `check` (rules only, no decision-model call)."""
    cand, why = unpack(doc, names)
    if cand is None:
        return f"format: {why}"
    try:
        out = fw2("check", cand=cand)
    except BudgetStop as e:                                      # a broken check never triggers a repair
        log(type="check_failed", why=str(e)[:300])
        return ""
    return "" if out.get("ok") else out.get("why", "rejected")


# ------------------------------------------------------------------------------------------------ library glue
class SonnetLLM(BaseLLM):
    """Meta-LLM: Claude Sonnet through headless Claude Code (or the dry-run stub)."""

    def __init__(self, names, stub, repair=True):
        super().__init__()
        self.names, self.stub, self.repair, self.k, self.claude_calls = names, stub, repair, 0, 0
        self.tag = "evo"
        self.lock = threading.Lock()

    def _next_k(self):
        with self.lock:
            self.k += 1
            return self.k

    def _call(self, k, prompt, tag):
        if self.stub:
            return stub_reply(prompt, k, self.names)
        try:
            reply, meta = HW.write_raw(prompt, model="sonnet", log_path=G / "llm" / f"{k:03d}_{tag}.json")
            with self.lock:
                self.claude_calls += 1 + int(meta.get("attempt") or 0)
            return reply
        except Exception as e:                                   # failed after retries: child scores 0
            with self.lock:
                self.claude_calls += 3
            log(type="llm_failed", k=k, why=str(e)[:300])
            return ""

    def _one(self, prompt):
        """One library meta-prompt. If the child (the text the library will extract from <prompt> tags) fails to
        parse or fails the scorer's `check`, one repair call: the same
        meta-prompt plus the rejected document and the exact violation, asking to rewrite only the offending
        line(s). The repaired reply is returned whether or not it passes; a failing child then scores 0."""
        k, tag = self._next_k(), self.tag
        reply = self._call(k, prompt, tag)
        if not self.repair:
            return reply
        doc = extract_from_tag(reply, "<prompt>", "</prompt>")
        why = rule_violation(doc, self.names)
        if not why:
            return reply
        k2 = self._next_k()
        fix = (prompt + reply + "\n\nYour final prompt above was rejected: " + why + ". Rewrite only the offending "
               "line(s) so the document meets the format and the rules; keep every other line exactly as it is. "
               "Return the complete document bracketed with <prompt> and </prompt>.")
        reply2 = self._call(k2, fix, tag + "_repair")
        why2 = rule_violation(extract_from_tag(reply2, "<prompt>", "</prompt>"), self.names)
        log(type="repair", k=k, repair_k=k2, tag=tag, why=why, ok_after=not why2, why_after=why2)
        return reply2

    def _get_response(self, prompts, system_prompts):
        with ThreadPoolExecutor(SONNET_WORKERS) as ex:
            return list(ex.map(self._one, prompts))


class ScorerPredictor(BasePredictor):
    """Downstream model = the decision model through the scorer; xs are training item ids."""

    def __init__(self, llm, names):
        super().__init__(llm)
        self.names, self.extraction_description = names, ""
        self.evals = {}                                          # doc -> record
        self.items_scored, self.stopped = 0, ""

    def score_doc(self, doc, ids):
        cand, why = unpack(doc, self.names)
        rec = {"n": len(ids)}
        if cand is None:
            rec |= {"ok": False, "why": f"parse: {why}", "acc": 0.0}
            preds = {}
        else:
            try:
                out = fw2("train", "--ids", ",".join(ids), cand=cand)
            except BudgetStop as e:                              # scorer process failed (cap, API errors)
                self.stopped = str(e)
                raise
            if out.get("budget_exhausted"):
                self.stopped = out.get("why", "budget exhausted")
                raise BudgetStop(self.stopped)
            if not out.get("ok"):
                rec |= {"ok": False, "why": out.get("why", ""), "acc": 0.0}
                preds = {}
            else:
                self.items_scored += len(ids)
                preds = {str(k): v["pred"] for k, v in out["per_item"].items()}
                rec |= {"ok": True, "acc": out["accuracy"], "mean_p_gold": out["mean_p_gold"],
                        "usd_used": out["search_usd_used"]}
        rec["cand"] = cand
        self.evals[doc] = rec
        log(type="eval", ok=rec["ok"], acc=rec["acc"], why=rec.get("why", ""), n=len(ids),
            sha=hashlib.sha256(doc.encode()).hexdigest()[:12])
        return [str(preds.get(i, INVALID)).lower() for i in ids]

    def predict(self, prompts, xs, system_prompts=None):
        if isinstance(prompts, str):
            prompts = [prompts] * len(xs)
        groups = {}
        for j, (p, x) in enumerate(zip(prompts, xs)):
            groups.setdefault(p, []).append(j)
        preds = [INVALID] * len(xs)
        for p, js in groups.items():
            for j, y in zip(js, self.score_doc(p, [xs[j] for j in js])):
                preds[j] = y
        return preds, [f"{x}\n{y}" for x, y in zip(xs, preds)]

    def _extract_preds(self, preds):
        return preds


class BudgetGuard(BaseCallback):
    """Stop between generations when the search budget left cannot cover one more generation plus the val pick."""

    def __init__(self, pred, usd0):
        self.pred, self.usd0, self.gen = pred, usd0, 0

    def on_step_end(self, optimizer):
        self.gen += 1
        b = fw2("budget")
        rate = max(MIN_USD_PER_CALL, (b["search_usd_used"] - self.usd0) / max(1, self.pred.items_scored))
        need = 1.2 * rate * (POP * DEV_N + POP * VAL_N)
        log(type="generation", gen=self.gen, scores=[round(float(s), 4) for s in optimizer.scores],
            usd_used=b["search_usd_used"], usd_left=b["search_usd_left"], usd_per_item=rate, need_next=need,
            claude_calls=optimizer.meta_llm.claude_calls)
        if self.gen < GENS and b["search_usd_left"] < need:
            self.pred.stopped = f"budget guard: ${b['search_usd_left']:.3f} left < ${need:.3f} needed"
            log(type="stop", why=self.pred.stopped)
            return False
        return True


# ------------------------------------------------------------------------------------------------ dry-run stub
def stub_reply(prompt, k, names):
    """A reply in the library's format: the last packed document in the meta-prompt with one or two descriptions
    changed. Every 7th reply is malformed and every 11th breaks the 30-word rule, to exercise the 0-score paths.
    A repair request is answered by shortening over-long descriptions (repair succeeds) or, for a malformed
    document, with the same malformed document (repair fails)."""
    repair = "Your final prompt above was rejected" in prompt
    i = prompt.rfind("INSTRUCTION:")
    if i < 0:
        return "<prompt>no document</prompt>"
    lines = []
    for ln in prompt[i:].splitlines():
        if lines and not (ln.strip().upper() == "OPTIONS:" or any(ln.startswith(n + ":") for n in names)):
            break
        lines.append(ln)
    cand, _ = unpack("\n".join(lines), names)
    if repair:
        if cand is None:
            return "<prompt>INSTRUCTION: broken document</prompt>"
        d = cand["descriptions"]
        for n in names:
            if len(d[n].split()) > 30:
                d[n] = f"dry repaired text {k}"
        return "<prompt>" + pack(cand["instruction"], d, names) + "</prompt>"
    if cand is None or k % 7 == 0:
        return "1. Different parts: ...\n<prompt>INSTRUCTION: broken document</prompt>"
    rng = random.Random(k)
    d = cand["descriptions"]
    for n in rng.sample(names, 2):
        d[n] = f"dry stub text {k} " + " ".join(d[n].split()[:6])
    if k % 11 == 0:
        d[names[0]] = " ".join(["word"] * 40)
    return "1. stub steps\n2. ...\n<prompt>" + pack(cand["instruction"], d, names) + "</prompt>"


# ------------------------------------------------------------------------------------------------ run
def log(**rec):
    G.mkdir(parents=True, exist_ok=True)
    with open(G / "adapter.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}, ensure_ascii=False) + "\n")


def task_description(ctx, n_options):
    return (f"The prompt is a document read by a decision model that {ctx['domain']}. Its first line is "
            "`INSTRUCTION: ` followed by the instruction the model reads before choosing, on one line. Then comes a "
            f"line `OPTIONS:` and exactly one line per option, `name: description`, for all {n_options} options, in the same "
            "order, each option name copied exactly as given: only the text after the colon may change. The model "
            "reads the instruction and every description and returns a probability for each option; a prompt is "
            "scored by the model's accuracy on labelled requests. A document that drops, renames or adds "
            f"an option, or breaks a rule, scores 0. {ctx['desc']} {ctx['instr']}")


def setup(llm_mode):
    G.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=str(G / "library.log"), level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s", force=True)
    ctx = study_context()
    seed_file = G / "seed.json"
    fw2("seed", "--out", str(seed_file))
    seed = json.loads(seed_file.read_text(encoding="utf-8"))
    names = list(seed["descriptions"])
    stub = llm_mode == "stub" or (llm_mode == "auto" and DRY)
    return ctx, seed, names, SonnetLLM(names, stub)


def initial_population(seed_doc, names, llm, td):
    meta = f"The instruction below is a prompt document for this task: {td}\n\n" + PROMPT_VARIATION_TEMPLATE
    llm.tag = "variation"
    docs = create_prompt_variation([seed_doc] * (POP - 1), llm, meta_prompt=meta)
    bad = [j for j, d in enumerate(docs) if d == seed_doc or docs.index(d) != j]
    if bad:                                                      # one re-request for duplicates (DE samples distinct)
        again = create_prompt_variation([seed_doc] * len(bad), llm, meta_prompt=meta)
        for j, d in zip(bad, again):
            docs[j] = d
    log(type="init", n=len(docs), parse_ok=[unpack(d, names)[0] is not None for d in docs], rerequested=len(bad))
    return [seed_doc] + docs


def cmd_run(a):
    if (G / "result.json").exists() and not DRY:
        raise SystemExit(f"{G / 'result.json'} exists: this run is already finished")
    np.random.seed(SEED)
    random.seed(SEED)
    t0 = time.time()
    ctx, seed, names, llm = setup(a.llm)
    log(type="start", dry=DRY, stub_llm=llm.stub, variant=a.variant, pop=POP, gens=GENS, dev_n=DEV_N)
    seed_doc = pack(seed["instruction"], seed["descriptions"], names)
    assert unpack(seed_doc, names)[0] == {"instruction": " ".join(seed["instruction"].split()),
                                          "descriptions": seed["descriptions"]}

    # the fixed dev set: the scorer's 200-item training subsample; gold read off the seed's scoring output
    out = fw2("train", "--n", str(DEV_N), "--seed", str(DEV_SEED), cand=unpack(seed_doc, names)[0])
    if not out.get("ok"):
        raise SystemExit(f"seed scoring failed: {out}")
    gold = {k: v["pred"] for k, v in out["per_item"].items()}
    gold |= {str(e["id"]): e["gold"] for e in out["errors"]}
    usd0 = out["search_usd_used"]
    df = pd.DataFrame({"x": list(gold), "y": list(gold.values())})
    td = task_description(ctx, len(names))
    task = ClassificationTask(df, task_description=td, x_column="x", y_column="y", eval_strategy="full",
                              n_subsamples=DEV_N, seed=SEED)
    pred = ScorerPredictor(llm, names)
    guard = BudgetGuard(pred, usd0)
    cbs = [FileOutputCallback(str(G / "library_trace"), file_type="csv"), guard]

    try:
        init = initial_population(seed_doc, names, llm, td)
        llm.tag = a.variant
        Opt = EvoPromptDE if a.variant == "de" else EvoPromptGA
        opt = Opt(predictor=pred, task=task, meta_llm=llm, initial_prompts=init, callbacks=cbs)
        opt.optimize(n_steps=GENS)                               # catches errors inside _step and stops the loop
        pop = [(p.construct_prompt(), float(s)) for p, s in zip(opt.prompts, opt.scores)]
    except BudgetStop as e:                                      # e.g. during the initial population's evaluation
        pred.stopped = pred.stopped or str(e)
        pop = sorted(((d, r["acc"]) for d, r in pred.evals.items()), key=lambda t: -t[1])[:POP]
    if not pred.stopped and guard.gen < GENS:
        pred.stopped = f"library stopped after {guard.gen} of {GENS} generations (see library.log)"
    if pred.stopped:
        log(type="stop", why=pred.stopped)
    (G / "population.json").write_text(json.dumps([{"dev_acc": s, "doc": d} for d, s in pop], indent=1,
                                                  ensure_ascii=False), encoding="utf-8")

    # final pick: validation accuracy over the valid members of the final population
    ranked = []
    for rank, (doc, dev_acc) in enumerate(pop):
        rec = pred.evals.get(doc) or {}
        if not rec.get("ok"):
            continue
        try:
            v = fw2("val", cand=rec["cand"])
        except BudgetStop as e:
            v = {"budget_exhausted": True, "why": str(e)}
        if v.get("budget_exhausted"):
            log(type="val_stopped", why=v.get("why"))
            break
        if v.get("ok"):
            ranked.append((v["accuracy"], dev_acc, -rank, rec["cand"]))
            log(type="val", rank=rank, dev_acc=dev_acc, val_acc=v["accuracy"])
    if ranked:
        val_acc, dev_acc, _, best = max(ranked, key=lambda t: t[:3])
    else:                                                        # nothing validated: best dev score, else the seed
        ok = [(s, d) for d, s in pop if (pred.evals.get(d) or {}).get("ok")]
        best = pred.evals[ok[0][1]]["cand"] if ok else unpack(seed_doc, names)[0]
        val_acc, dev_acc = None, (ok[0][0] if ok else None)
    (G / "best.json").write_text(json.dumps(best, indent=1, ensure_ascii=False), encoding="utf-8")
    n_valid = sum(1 for r in pred.evals.values() if r["ok"])
    note = (f"EvoPrompt-{a.variant.upper()} (promptolution 2.3.0), N={POP}, T={GENS}, dev {DEV_N} train items; "
            f"{len(pred.evals)} distinct candidates scored, {n_valid} valid; pick by val acc {val_acc} "
            f"(dev {dev_acc}) over {len(ranked)} validated; stop: {pred.stopped or 'all generations'}"
            + ("; DRY RUN" if DRY else ""))
    res = fw2("final", "--cand", str(G / "best.json"), "--llm-calls", str(llm.claude_calls if not llm.stub else llm.k),
              "--note", note)
    log(type="done", minutes=round((time.time() - t0) / 60, 1), claude_calls=llm.claude_calls, meta_calls=llm.k,
        note=note, result=res)
    print(json.dumps({"ok": True, "note": note, "result": res, "minutes": round((time.time() - t0) / 60, 1),
                      "claude_calls": llm.claude_calls, "meta_llm_calls": llm.k}, ensure_ascii=False))


def cmd_roundtrip(a):
    """Two real optimizer-LLM calls (one paraphrase, one DE step) and the rules check on each child: no decision model."""
    if not DRY:
        raise SystemExit("run the round-trip test with DOPT_DRY=1")
    ctx, seed, names, _ = setup("sonnet")
    llm = SonnetLLM(names, stub=False, repair=False)            # the 2-call format test: no repair calls
    td = task_description(ctx, len(names))
    seed_doc = pack(seed["instruction"], seed["descriptions"], names)
    llm.tag = "rt_variation"
    meta = f"The instruction below is a prompt document for this task: {td}\n\n" + PROMPT_VARIATION_TEMPLATE
    var = create_prompt_variation(seed_doc, llm, meta_prompt=meta)[0]
    from promptolution.utils.templates import EVOPROMPT_DE_TEMPLATE_TD
    de = (EVOPROMPT_DE_TEMPLATE_TD.replace("<task_desc>", td).replace("<prompt0>", seed_doc)
          .replace("<prompt1>", var).replace("<prompt2>", seed_doc).replace("<prompt3>", var))
    llm.tag = "rt_de"
    child = extract_from_tag(llm.get_response([de])[0], "<prompt>", "</prompt>")
    for tag, doc in (("variation", var), ("de_child", child)):
        cand, why = unpack(doc, names)
        chk = fw2("check", cand=cand) if cand else {"ok": False, "why": why}
        changed = [n for n in names if cand and cand["descriptions"][n] != seed["descriptions"][n]] if cand else []
        print(json.dumps({"doc": tag, "parsed": cand is not None, "why": why, "check": chk,
                          "options_changed": len(changed),
                          "instruction_changed": bool(cand) and cand["instruction"] != seed["instruction"],
                          "max_words": max((len(v.split()) for v in cand["descriptions"].values()), default=0)
                          if cand else None}, ensure_ascii=False))
    print(json.dumps({"claude_calls": llm.claude_calls}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "roundtrip"])
    ap.add_argument("--ds", required=True, choices=DATASETS)
    ap.add_argument("--variant", choices=["de", "ga"], default="de")
    ap.add_argument("--llm", choices=["auto", "stub", "sonnet"], default="auto",
                    help="auto: stub when DOPT_DRY=1, Sonnet otherwise")
    a = ap.parse_args()
    configure(a.ds)
    {"run": cmd_run, "roundtrip": cmd_roundtrip}[a.cmd](a)


if __name__ == "__main__":
    main()
