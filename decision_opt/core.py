"""Shared pieces of every adapter: Run (one optimizer on one dataset), the scorer, the text rules, feedback lines.

Settings shared by all optimizers (paper, Section 3 and Appendix A):
  start        the one-line description of every option and the dataset's base instruction
  data         500 training items (the optimizer may read their texts, gold options and the model's choices) and
               300 validation items (accuracy only); held-out and fresh items never reach an optimizer
  rules        at most 30 words per description and 150 for the instruction; no text may copy five consecutive
               words of a training request; no example requests (stated in every optimizer prompt). Only text the
               optimizer changed is checked.
  steps        30 optimizer steps (proposals) for the step-wise libraries
  search cap   $3.00 of decision-model spend per run, enforced in the scorer (DOPT_SEARCH_CAP)

Environment
  DOPT_DRY=1          random scorer and stub writer: no API key, no network, no Claude Code
  DOPT_RUNS           where run folders go (default <repo>/runs); spend logs in <runs>/spend/
  DOPT_SEARCH_CAP     per-run decision-model search cap in USD (default 3.00)
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import data
from . import decision_model as dm

REPO = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get("DOPT_RUNS", REPO / "runs"))
SPEND = RUNS / "spend"
DRY = os.environ.get("DOPT_DRY") == "1"
MODEL = "jev"                                                    # decision model of every optimization run

SEARCH_CAP = float(os.environ.get("DOPT_SEARCH_CAP", "3.00"))   # decision-model spend per optimizer run
MAXW = 30                                                        # words per description
INSTR_MAXW = 150                                                 # words in the instruction
STEPS = 30                                                       # optimizer steps (proposals) per run
K_OPT = 2                                                        # options a GEPA / TextGrad / Trace step may edit
MB_STEP = 20                                                     # minibatch per step (GEPA's default of 3 rarely holds
                                                                 # an error at 85-93% accuracy)
RULES_DESC = (f"Rules for the description: at most {MAXW} words; say what the option covers and, where useful, what "
              "it does not; never quote, copy or closely paraphrase a specific request, and never list example "
              "requests; plain text, no markdown.")
RULES_INSTR = (f"Rules for the instruction: at most {INSTR_MAXW} words; it may state general conventions for choosing "
               "between options; never quote, copy or closely paraphrase a specific request, and never list example "
               "requests; plain text, no markdown.")


def jread(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def jwrite(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def words(s):
    return re.findall(r"[a-z0-9']+", s.lower())


def pred_pg(Z, y):
    """Arg-max prediction (-1 for an unscored row) and p(gold) per item."""
    bad = np.isnan(Z).any(1)
    Zc = np.nan_to_num(Z, nan=-1e9)
    pred = np.where(bad, -1, Zc.argmax(1))
    pg = np.where(bad, 0.0, np.exp(Zc[np.arange(len(y)), y]))
    return pred, pg


class BudgetOut(Exception):
    """The run's search cap is reached; the library's stop callback ends the run."""


# ------------------------------------------------------------------------------------------------ scorer
def scorer(D, label, max_usd, model=MODEL, workers=8):
    """run(items, desc, instr) -> log-probabilities (items x options) in canonical option order, plus the ledger.
    Option order is shuffled per item with a seed fixed by the item (D['seed_fn']); identical requests are served
    from the disk cache; a refusal is recorded (row of -inf, item in run.refused) and not retried."""
    refused = set()
    if DRY:
        def run(items, desc, instr=None):
            key = sha({"d": desc, "i": instr or ""})
            return dm.random_logits(key, items, len(D["names"]), D["gold"])
        run.refused = refused
        return run, dm.Ledger(0.0, label + " (dry)", None)
    ledger = dm.Ledger(max_usd, label, SPEND)
    m = dm.DecisionModel(model, ledger)

    def run(items, desc, instr=None):
        instr = instr or D["instr"]
        opts = [dm.option_text(n, desc.get(n, "")) for n in D["names"]]
        Z = np.full((len(items), len(opts)), np.nan)

        def one(j):
            i = int(items[j])
            try:
                Z[j] = dm.shuffled_logits(m, D["texts"][i], opts, instr, D["seed_fn"](i))
            except dm.Refusal:
                refused.add(i)
                Z[j] = -np.inf
        todo = list(range(len(items)))
        for k in range(4):                                   # rows left unscored are retried (not refusals)
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(one, todo))
            todo = [j for j in todo if np.isnan(Z[j]).any()]
            if not todo:
                break
            time.sleep(15 * (k + 1))
        if todo:
            raise SystemExit(f"{len(todo)} items failed after retries")
        return Z
    run.refused = refused
    return run, ledger


# ------------------------------------------------------------------------------------------------ optimizer LLM
def stub_json(prompt):
    """Dry-run writer for JSON replies: fills every '"key": "..."' field and rewrites the first two '- name:' lines."""
    m = re.findall(r'"([a-z_]+)": "\.\.\."', prompt)
    opt = re.findall(r"^- ([^:\n]+): ", prompt, flags=re.M)
    return {k: "dry text for the stub writer" for k in m} | {"descriptions": {o: "dry stub text" for o in opt[:2]},
                                                              "instruction": None, "reason": "dry stub reason"}


def stub_raw(prompt, tag, k):
    """Dry-run writer for free-text replies, in the format the calling library parses."""
    if "<IMPROVED_VARIABLE>" in prompt:
        return f"<IMPROVED_VARIABLE>dry stub text {k}</IMPROVED_VARIABLE>"
    if tag == "trace":
        block = prompt.split("#Variables")[-1].split("#Constraints")[0]
        vs = re.findall(r"^\(str\) (\w+)=", block, re.M)
        return json.dumps({"reasoning": "dry", "answer": "", "suggestion": {v: f"dry stub text {k}" for v in vs}})
    if tag == "mipro":
        fields = re.findall(r"<(\w+)>\s*\{\1\}", prompt.split("Output format (replace placeholders):")[-1])
        return "\n".join(f"<{f}>\ndry stub text {k}\n</{f}>" for f in fields)
    return f"```\ndry stub text {k}\n```"


class Run:
    """One optimizer on one dataset: data, the start set, the text rules, scoring under the search cap, logging."""

    def __init__(self, ds, fw, model=MODEL):
        self.D, self.ds, self.fw, self.model = data.load(ds), ds, fw, model
        self.names, self.texts, self.gold = self.D["names"], self.D["texts"], self.D["gold"]
        self.train, self.val = self.D["train"], self.D["val"]
        self.G = RUNS / ds / (fw + ("" if model == MODEL else f"_{model}"))
        self.G.mkdir(parents=True, exist_ok=True)
        self.seed = data.oneline(ds)
        self.instr0 = self.D["instr"]
        self.grams = set()
        for i in self.train:                                     # the only requests any optimizer is shown
            w = words(self.texts[i])
            self.grams |= {" ".join(w[k:k + 5]) for k in range(len(w) - 4)}
        self.n_llm = 0
        self.lock = threading.Lock()
        self.rng = np.random.default_rng(20261225)
        self._sc = None

    def label(self):
        return f"{self.ds} {self.model} {self.fw}-search"

    # ---- bookkeeping
    def log(self, **rec):
        with self.lock, open(self.G / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(t=dt.datetime.now().isoformat(timespec="seconds"), **rec), ensure_ascii=False)
                    + "\n")

    def used(self):
        """Search spend: booked before this process (a restart) plus this process's ledger."""
        if not hasattr(self, "_base"):
            self._base = 0.0 if DRY else dm.spent_with_prefix(SPEND, self.label())
        return self._base + (self._sc[1].spent if self._sc else 0.0)

    def score(self, items, desc, instr=None, step="eval"):
        """One scorer for the whole run, so thread-parallel library calls share one cap; reaching the cap raises
        BudgetOut. Returns ({item: predicted option index}, {item: p(gold)})."""
        with self.lock:
            if self.used() >= SEARCH_CAP and not DRY:
                raise BudgetOut()
            if self._sc is None:
                self._sc = scorer(self.D, self.label(), SEARCH_CAP - self._base, self.model)
        try:
            Z = self._sc[0](np.array(items), desc, instr)
        except dm.BudgetExceeded:
            raise BudgetOut()
        y = np.array([self.gold[i] for i in items])
        pred, pg = pred_pg(Z, y)
        return {int(i): int(p) for i, p in zip(items, pred)}, {int(i): float(g) for i, g in zip(items, pg)}

    def acc(self, items, pred):
        return float(np.mean([pred[i] == self.gold[i] for i in items]))

    # ---- optimizer LLM
    def llm(self, prompt, tag):
        """JSON-reply writer call (Sonnet through headless Claude Code; stub in dry mode)."""
        with self.lock:
            self.n_llm += 1
            k = self.n_llm
        if DRY:
            return stub_json(prompt)
        from .writer import write_json
        return write_json(prompt, model="sonnet", log_path=self.G / "llm" / f"{k:03d}_{tag}.json")[0]

    def raw(self, prompt, tag):
        """Free-text writer call (the library parses the reply)."""
        with self.lock:
            self.n_llm += 1
            k = self.n_llm
        if DRY:
            return stub_raw(prompt, tag, k)
        from .writer import write_raw
        return write_raw(prompt, model="sonnet", log_path=self.G / "llm" / f"{k:03d}_{tag}.json")[0]

    # ---- the text rules
    def bad_text(self, s, maxw):
        why = []
        if not s.strip():
            why.append("empty")
        if len(s.split()) > maxw:
            why.append(f"{len(s.split())} words, the limit is {maxw}")
        w = words(s)
        hit = [" ".join(w[k:k + 5]) for k in range(len(w) - 4) if " ".join(w[k:k + 5]) in self.grams]
        if hit:
            why.append(f"copies 5+ words from a training request ('{hit[0]}')")
        return "; ".join(why)

    def finish(self, desc, instr, **extra):
        res = dict(framework=self.fw, dataset=self.ds, descriptions=desc, instruction=instr,
                   search_usd=self.used(), llm_calls=self.n_llm, decision_model=dm.MODELS[self.model]["label"],
                   start="one-line descriptions and the base instruction, all options", dry=DRY,
                   words_mean=float(np.mean([len(desc[n].split()) for n in self.names])),
                   instruction_words=len(instr.split()), **extra)
        jwrite(self.G / "result.json", res)
        print(f"{self.ds} {self.fw}: done; search ${res['search_usd']:.3f}, {self.n_llm} optimizer-LLM calls, "
              f"{res['words_mean']:.1f} words per description, instruction {res['instruction_words']} words")


# ------------------------------------------------------------------------------------------------ shared rules
def candidate_violation(R, cand):
    """The text rules on a full candidate {"instruction": ..., <option>: ...}; '' when it passes. Only text the
    optimizer wrote is checked: two one-line descriptions share five words with a training request, and checking
    unchanged text zeroed every GEPA candidate in a trial run."""
    if cand["instruction"] != R.instr0:
        bad = R.bad_text(cand["instruction"], INSTR_MAXW)
        if bad:
            return f"instruction: {bad}"
    for n in R.names:
        if cand[n] == R.seed[n]:
            continue
        bad = R.bad_text(cand[n], MAXW)
        if bad:
            return f"{n}: {bad}"
    return ""


def feedback_line(R, i, pred, pg, desc):
    """Per-item feedback: the chosen and the correct option with their descriptions and p(correct)."""
    g, p = R.gold[i], pred[i]
    if p == g:
        return f"Correct (p(correct) {pg[i]:.2f})."
    chosen = R.names[p] if p >= 0 else "none"
    return (f"Wrong: the model chose {chosen} (description: \"{desc.get(chosen, '')}\"), but the correct option is "
            f"{R.names[g]} (description: \"{desc[R.names[g]]}\"); p(correct) {pg[i]:.2f}.")


def error_report(R, items, pred, pg, desc):
    bad = [i for i in items if pred[i] != R.gold[i]]
    lines = [f"Routed correctly: {len(items) - len(bad)} of {len(items)} requests. Misrouted requests:"]
    lines += [f'- Request: "{R.texts[i]}". ' + feedback_line(R, i, pred, pg, desc) for i in bad]
    return "\n".join(lines)


def involved(R, items, pred, k=K_OPT):
    """The k options carrying most of the minibatch's errors (each error counts for its gold and its chosen option)."""
    load_ = Counter()
    for i in items:
        if pred[i] != R.gold[i]:
            load_[R.gold[i]] += 1
            if pred[i] >= 0:
                load_[pred[i]] += 1
    return [c for c, _ in load_.most_common(k)]


def keep_valid(R, old, new, maxw):
    """The text rules on one field: the new text, or the old one (logged) if the new text breaks a rule."""
    new = " ".join(str(new or "").split())
    bad = R.bad_text(new, maxw)
    if bad:
        R.log(type="reverted_field", why=bad, text=new)
        return old
    return new


def validate_or_revert(R, t, desc, instr, cand_desc, cand_instr, best_acc, **info):
    """TextGrad's prompt-optimization recipe: score the stepped texts on validation, keep them if accuracy holds or
    rises, else revert."""
    if cand_desc == desc and cand_instr == instr:
        R.log(type="step", it=t, why="no valid change", **info)
        return desc, instr, best_acc
    pv, _ = R.score(R.val, cand_desc, cand_instr, step="val")
    acc = R.acc(R.val, pv)
    keep = acc >= best_acc
    R.log(type="step", it=t, val_acc=acc, best_before=best_acc, kept=keep,
          changed=[n for n in R.names if cand_desc[n] != desc[n]], instr_changed=cand_instr != instr, **info)
    return (cand_desc, cand_instr, acc) if keep else (desc, instr, best_acc)


class FileLog:
    """Library progress messages go to <run>/library.log, not the console."""

    def __init__(self, path):
        self.path = path

    def log(self, message, *a, **k):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(str(message) + "\n")


def offline_libs():
    """litellm (imported by textgrad and opto) fetches a price list from the network at import unless told not to."""
    os.environ.setdefault("LITELLM_OFFLINE_MODE", "true")
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
