"""SAMMO (Schnabel & Neville, Findings of EMNLP 2024, arXiv 2404.02319) through the `sammo` library, with Jev 1.14.

A prompt is a symbolic program of named sections; mutators act on individual sections (selected by CSS-style
selectors over the program); a search strategy (beam search in all of the paper's experiments) keeps the best
programs by a training objective.

Library. sammo 0.3.3 (MIT; https://github.com/microsoft/sammo, the PyPI wheel = tag 0.3.3, commit 2137815b), in its
own environment (Python 3.12, pyglove 0.4.5). Used unchanged: `BeamSearch` (search loop, beam update, add_previous,
max_evals, action statistics), `Optimizer.validate` (final pick), `Paraphrase` and `InduceInstructions` (mutators),
`APO`'s gradient -> edit structure (re-stated in `SectionAPO`, see below), `Output` / `MetaPrompt` / `Section` /
`PlainFormatter` / `DataTable` / `GenerateText` / `ForEach` / `ExtractRegex` / `Template`, the CSS selectors and
`Mutator.applicable`.

The candidate as a SAMMO program:
    Output(DecisionModel(MetaPrompt([Section("Instruction", <instruction>, reference_id="instruction"),
                                     Section(<option name>, <description>, reference_id="opt<k>",
                                             reference_classes=["option"])  for every option, in dataset order],
                                    data_formatter=PlainFormatter())),
           minibatch_size=10**6)
`DecisionModel` is our only component: running the program on a DataTable converts it into a candidate JSON and
scores it with `python -m decision_opt.score train --ids ...` (training rows) or `... val` (validation table: ids
only, accuracy only), run by DOPT_SCORER_PYTHON in a subprocess (DOPT_DRY inherited), returning the chosen option per
row. So SAMMO's own evaluation path (`Output.arun` -> objective) and APO's error collection both go through the
shared scorer. Results are memoised per (candidate, items) in-process, and scorer calls run one at a time (the scorer
itself uses 8 threads), so the per-run cap check stays exact.

Settings (30 proposals, as every optimizer in the paper):
  * Strategy: BeamSearch, the paper's strategy for every experiment (its instruction-tuning script: beam_width 4,
    mutations_per_beam 2, depth 4, n_initial_candidates 4, add_previous True; budget B = 48 evaluations). Here:
    beam_width 4, mutations_per_beam 2, add_previous True, n_initial_candidates 1 (the start set), max_evals 31 =
    the start set + 30 proposals; depth 8 is only an upper bound, max_evals binds.
  * Mutators (the paper script's "sammo" bag, applied per section), one flat `StudyBag(BagOfMutators)`:
      instruction section: SectionAPO, Paraphrase, InduceInstructions;
      each option section k: SectionAPO, Paraphrase.
    APO settings as the paper script: num_gradients 2, steps_per_gradient 1, num_rewrites 0, minibatch = the whole
    fit set, num_sampled_errors 4. InduceInstructions sees 5 random (request, gold option) training pairs per call.
    Excluded: every mutator that adds few-shot examples or data to the prompt, mutators that drop or duplicate
    sections (the decision model always reads one instruction and every `name: description` line), format mutators
    (the scorer fixes the rendering), and compression-oriented mutators.
  * Focusing (which option section a mutation edits): an option's mutators are applicable only if that option is
    among the K_FOCUS = 3 options carrying most of the candidate's fit-set errors (as gold or as the wrong choice).
    SectionAPO on an option shows only the errors that involve that option.
  * Objective: accuracy of the decision model on the fit set (default all 500 training items). Rule-violating
    candidates score 0 and are not mutated further.
  * Final pick: `Optimizer.validate(val_table, k_best=5)`: the 5 best fit-set candidates are scored on the 300
    validation items and the best validation accuracy wins.
  * Stop: max_evals; or the search cap; or when the search budget left cannot cover one more fit evaluation plus the
    validation pick. Stopping makes every mutator inapplicable, so BeamSearch ends through its own exit.
  * Optimizer LLM: a custom SAMMO Runner (`ClaudeRunner`): every GenerateText call is Claude Sonnet through headless
    Claude Code (decision_opt.writer.write_raw), at most 4 at a time, each logged under <run>/llm/.

Deviations from the library / paper defaults:
  1. 30 proposals (max_evals 31) instead of B = 48; 1 initial candidate (the start set) instead of 4.
  2. Section prompts: Paraphrase gets `rewrite_instructions` = its template plus what the section is, the text rules
     and "reply with the text only"; InduceInstructions' template gets the rules line; SectionAPO re-states
     APO.mutate with the section named, the rules before the edit's output cue, the option-filtered error sample and
     the section text shown as text.
  3. `StudyBag` fixes BagOfMutators.mutate's n_mutations == 1 path (0.3.3 passes random_state as n_mutations there
     and never sets the chosen mutator's objective); it caps n by the proposals left under max_evals and returns
     nothing once the search is stopped.
  4. Focusing via applicable() with error load (above); rule-violating candidates are not mutated.
  5. SAMMO's `randomness` / `seed` are not passed (Claude Code has no temperature setting). No response cache.
  6. Evaluation goes through the shared scorer (DecisionModel), not an LLM rendering of the MetaPrompt.
  7. SectionAPO applies the edit's <START> extraction outside the ForEach over gradients (APO: inside), which avoids
     an extra, discarded LLM call per APO mutation in SAMMO 0.3.3's scheduler.

  python adapters/sammo_adapter.py run --ds b77 [--n-fit 500]
  DOPT_DRY=1 python adapters/sammo_adapter.py run --ds b77     # random scorer + stub LLM (no API call)
  DOPT_DRY=1 python adapters/sammo_adapter.py probe --ds b77   # random scorer + 3 real LLM calls
Output: <runs>/<ds>/sammo/ (log.jsonl, sammo_log.jsonl, fit_log.json, cands/, llm/, best.json, result.json).
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import logging
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import pyglove as pg                                             # noqa: E402

import sammo                                                     # noqa: E402
from sammo.base import Component, Costs, EvaluationScore, LLMResult, NonEmptyResult, Runner, Template
from sammo.components import ForEach, GenerateText, Output
from sammo.data import DataTable
from sammo.dataformatters import PlainFormatter
from sammo.extractors import ExtractRegex
from sammo.instructions import MetaPrompt, Section
from sammo.mutators import APO, BagOfMutators, InduceInstructions, MutatedCandidate, Paraphrase
from sammo.search import BeamSearch

import importlib.metadata as _md

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from decision_opt import writer as HW                            # noqa: E402  (stdlib only)
from decision_opt.data import DATASETS                           # noqa: E402  (stdlib only)

FW = "sammo"
SCORER_PY = os.environ.get("DOPT_SCORER_PYTHON", sys.executable)
RUNS = Path(os.environ.get("DOPT_RUNS", REPO / "runs"))
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=str(REPO))
DS, G = None, None                                               # set by configure()
DRY = os.environ.get("DOPT_DRY") == "1"
SAMMO_VERSION = _md.version("sammo")

STEPS = 30                                                       # = decision_opt.core.STEPS (checked at start-up)
BEAM_WIDTH, MUT_PER_BEAM, N_INITIAL, DEPTH = 4, 2, 1, 8
MAX_EVALS = N_INITIAL + STEPS
APO_KW = dict(num_gradients=2, steps_per_gradient=1, num_rewrites=0, num_sampled_errors=4, minibatch_size=None)
N_INCONTEXT = 5
K_FOCUS = 3
K_BEST = 5
VAL_N = 300
MIN_USD_PER_CALL = 0.15 / 1000
SONNET_WORKERS = 4
INVALID = "__invalid__"


def configure(ds):
    global DS, G
    DS, G = ds, RUNS / ds / FW


def log(**rec):
    G.mkdir(parents=True, exist_ok=True)
    with open(G / "sammo_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------------------------------------ scorer bridge
class ScorerFailed(Exception):
    pass


def cand_key(cand):
    return json.dumps(cand, ensure_ascii=False, sort_keys=True)


def cand_sha(cand):
    return hashlib.sha256(cand_key(cand).encode()).hexdigest()[:16]


def fw2(cmd, *args, cand=None):
    """One `python -m decision_opt.score` call with the scorer's python; returns its JSON (DOPT_DRY is inherited)."""
    argv = [SCORER_PY, "-m", "decision_opt.score", cmd, "--ds", DS, "--fw", FW, *args]
    if cand is not None:
        (G / "cands").mkdir(parents=True, exist_ok=True)
        f = G / "cands" / f"{cand_sha(cand)}.json"
        f.write_text(json.dumps(cand, ensure_ascii=False, indent=1), encoding="utf-8")
        argv += ["--cand", str(f)]
    r = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", cwd=str(REPO), env=ENV)
    if r.returncode != 0:
        raise ScorerFailed(f"scorer {cmd} exited {r.returncode}: {r.stderr.strip()[-500:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def study_context():
    """Training texts and gold options (the optimizer may see them), validation ids (never texts), rule texts and the
    task's wording, read from decision_opt with the scorer's python (no API call)."""
    code = ("import json; from decision_opt import core as F, data; D = data.load('" + DS + "'); n = D['names']; "
            "print(json.dumps({'names': n, 'instr0': D['instr'], 'seed': data.oneline('" + DS + "'), "
            "'domain': D['domain'], "
            "'train': [int(i) for i in D['train']], 'val': [int(i) for i in D['val']], "
            "'texts': {int(i): D['texts'][i] for i in D['train']}, 'gold': {int(i): n[D['gold'][i]] for i in D['train']}, "
            "'rules_desc': F.RULES_DESC, 'rules_instr': F.RULES_INSTR, 'maxw': F.MAXW, 'imaxw': F.INSTR_MAXW, "
            "'steps': F.STEPS}))")
    r = subprocess.run([SCORER_PY, "-c", code], capture_output=True, text=True, encoding="utf-8", cwd=str(REPO),
                       env=ENV, check=True)
    ctx = json.loads(r.stdout.strip().splitlines()[-1])
    ctx["texts"] = {int(k): v for k, v in ctx["texts"].items()}
    ctx["gold"] = {int(k): v for k, v in ctx["gold"].items()}
    if ctx["steps"] != STEPS:
        raise SystemExit(f"decision_opt.core.STEPS is {ctx['steps']}, this adapter assumes {STEPS}")
    return ctx


class Bridge:
    """Shared state between SAMMO's async world and the study's scorer (module-level: SAMMO clones programs and
    mutators symbolically, so they carry no references to it)."""

    def __init__(self, ctx, fit_ids):
        self.ctx, self.names = ctx, ctx["names"]
        self.id_of = {t: i for i, t in ctx["texts"].items()}
        self.fit_ids = list(fit_ids)
        self.memo = {}                    # (cand key, split, ids) -> scored dict
        self.focus_load = {}              # cand key -> Counter(option -> errors) on the fit set
        self.rejected = set()             # cand keys the scorer rejected (rules)
        self.stop, self.stop_why = False, ""
        self.items_scored, self.n_scorer_calls = 0, 0
        self.usd_used, self.cap = 0.0, None
        self.issued, self.in_flight = 0, 0
        self._lock, self._lock_loop = None, None

    def lock(self):
        loop = asyncio.get_running_loop()                        # SAMMO runs fit and validate in separate loops
        if self._lock_loop is not loop:
            self._lock, self._lock_loop = asyncio.Lock(), loop
        return self._lock

    def rate(self):
        return max(MIN_USD_PER_CALL, self.usd_used / self.items_scored if self.items_scored else 0.0)

    def reserve_usd(self):
        return K_BEST * VAL_N * self.rate() * 1.2

    def halt(self, why):
        if not self.stop:
            self.stop, self.stop_why = True, why
            log(type="stop", why=why, usd_used=self.usd_used)

    def budget_ok(self, out, n_next):
        self.usd_used, self.cap = float(out["search_usd_used"]), float(out["cap"])
        left = float(out["search_usd_left"])
        need = n_next * self.rate() * 1.2 + self.reserve_usd()
        if left < need:
            self.halt(f"budget: ${left:.3f} left < ${need:.3f} (one more fit evaluation + validation pick)")

    async def score(self, cand, split, inputs):
        n = len(inputs)
        if split == "train":
            ids = [self.id_of[t] for t in inputs]
        else:
            ids = list(range(n))
        key = (cand_key(cand), split, tuple(ids))
        if key in self.memo:
            return self.memo[key]
        async with self.lock():
            if key in self.memo:
                return self.memo[key]
            if split == "train" and self.stop:
                return {"ok": False, "why": f"search stopped ({self.stop_why})", "preds": [INVALID] * n,
                        "split": split, "stopped": True}
            if split == "train":
                out = await asyncio.to_thread(fw2, "train", "--ids", ",".join(map(str, ids)), cand=cand)
            else:
                out = await asyncio.to_thread(fw2, "val", cand=cand)
            self.n_scorer_calls += 1
            res = {"ok": bool(out.get("ok")), "why": out.get("why", ""), "split": split, "n": out.get("n", n),
                   "accuracy": out.get("accuracy", 0.0), "mean_p_gold": out.get("mean_p_gold")}
            if out.get("budget_exhausted"):
                self.halt("scorer: search budget exhausted")
            if res["ok"] and split == "train":
                self.items_scored += n
                per = {int(k): v["pred"] for k, v in out["per_item"].items()}
                res["preds"] = [per.get(i, INVALID) for i in ids]
                if sorted(ids) == sorted(self.fit_ids):
                    load = collections.Counter()
                    for e in out["errors"]:
                        load[e["gold"]] += 1
                        if e["chosen"] in self.names:
                            load[e["chosen"]] += 1
                    self.focus_load[key[0]] = load
            else:
                res["preds"] = [INVALID] * n
                if not res["ok"] and "rule violation" in res["why"]:
                    self.rejected.add(key[0])
            if "search_usd_used" in out:
                self.budget_ok(out, len(self.fit_ids))
            self.memo[key] = res
            log(type="eval", split=split, ok=res["ok"], acc=res["accuracy"], n=res["n"], why=res["why"],
                sha=cand_sha(cand), changed=changed_sections(cand, self.ctx), usd_used=self.usd_used)
            return res

    def focus(self, cand):
        load = self.focus_load.get(cand_key(cand))
        return [] if not load else [o for o, _ in load.most_common(K_FOCUS)]


BRIDGE: Bridge | None = None


def changed_sections(cand, ctx):
    ch = ["instruction"] if cand["instruction"] != ctx["instr0"] else []
    return ch + [n for n in ctx["names"] if cand["descriptions"][n] != ctx["seed"][n]]


# ------------------------------------------------------------------------------------------------ the program
def section_text(node):
    return " ".join(node.static_text().split())


_CAND_CACHE = {}                                                 # id(program) -> (program, candidate)


def to_candidate(program):
    """SAMMO program -> study candidate JSON (one find_all over the program's sections). Programs are not changed
    after creation (SAMMO clones before every edit), so the conversion is cached; the cache keeps them alive."""
    hit = _CAND_CACHE.get(id(program))
    if hit is not None and hit[0] is program:
        return hit[1]
    by_id = {}
    for m in program.sym_root.find_all("section"):           # selector paths are relative to the program root
        rid = m.node.sym_init_args.get("reference_id")
        if rid:
            by_id[rid] = section_text(m.node)
    names = BRIDGE.names
    cand = {"instruction": by_id["instruction"], "descriptions": {n: by_id[f"opt{k}"] for k, n in enumerate(names)}}
    _CAND_CACHE[id(program)] = (program, cand)
    return cand


class ScoredResult(NonEmptyResult):
    """The decision model's choices for a minibatch, plus the scorer's record (read by the objective)."""


class DecisionModel(Component):
    """Runs the program: the decision model through decision_opt.score, not an LLM rendering of the MetaPrompt."""

    NEEDS_SCHEDULING = True

    async def _call(self, runner, context, dynamic_context=None):
        data = context["data"]
        split = (data["constants"] or {}).get("split", "train")
        res = await BRIDGE.score(to_candidate(self), split, list(data["inputs"]))
        r = ScoredResult(list(res["preds"]), op=self)
        r.scored = res
        return r


def make_program(instruction, desc, names):
    sections = [Section("Instruction", instruction, reference_id="instruction")]
    sections += [Section(n, desc[n], reference_id=f"opt{k}", reference_classes=["option"]) for k, n in enumerate(names)]
    return Output(DecisionModel(MetaPrompt(sections, render_as="raw", data_formatter=PlainFormatter())),
                  minibatch_size=10 ** 6)


def objective(y_true: DataTable, y_pred: DataTable, *args) -> EvaluationScore:
    """Accuracy as reported by the scorer (0 for a rejected or unscored candidate); mistakes = row indices."""
    rv = y_pred.outputs.raw_values
    sc = getattr(rv[0].parent, "scored", None) if rv and rv[0] is not None else None
    if not sc or not sc.get("ok"):
        return EvaluationScore(0.0, [], {"why": (sc or {}).get("why", "no score")})
    mistakes = []
    if sc["split"] == "train":
        t, p = y_true.outputs.normalized_values(), y_pred.outputs.normalized_values(on_empty="")
        mistakes = [i for i, (a, b) in enumerate(zip(t, p)) if a != b]
    return EvaluationScore(float(sc["accuracy"]), mistakes, {"split": sc["split"], "n": sc["n"],
                                                             "mean_p_gold": sc.get("mean_p_gold")})


# ------------------------------------------------------------------------------------------------ the optimizer LLM
def stub_reply(prompt, k):
    """Dry run: a reply in each mutator's format; every 9th text breaks the word limit (exercises rejection)."""
    long = " ".join(["overlong"] * 40)
    if "reasons why" in prompt:
        return "<START>dry reason one</START>\n<START>dry reason two</START>"
    if "<START> and </START>" in prompt:
        return f"<START>{long if k % 9 == 0 else f'dry stub edit {k}'}</START>"
    if prompt.startswith("Paraphrase"):
        return long if k % 9 == 0 else f"dry stub paraphrase {k}"
    if "instructions that were given" in prompt:
        return f"Dry stub induced instruction {k}."
    return f"dry stub text {k}"


class ClaudeRunner(Runner):
    """SAMMO Runner: each generate_text is one headless Claude Code call (Sonnet), or the dry-run stub."""

    def __init__(self, stub: bool = False):
        super().__init__()
        self._stub = stub
        self._k = 0
        self._calls = 0
        self._sem, self._sem_loop = None, None

    @property
    def n_calls(self):
        return self._calls if not self._stub else self._k

    async def generate_text(self, prompt, priority=0, system_prompt=None, history=None, randomness=0, seed=0,
                            max_tokens=None, json_mode=False, **kw):
        loop = asyncio.get_running_loop()
        if self._sem_loop is not loop:
            self._sem, self._sem_loop = asyncio.Semaphore(SONNET_WORKERS), loop
        self._k += 1
        k = self._k
        if self._stub:
            reply = stub_reply(prompt, k)
            G.joinpath("llm").mkdir(parents=True, exist_ok=True)
            (G / "llm" / f"{k:03d}_stub.json").write_text(json.dumps({"prompt": prompt, "reply": reply}, indent=1,
                                                                      ensure_ascii=False), encoding="utf-8")
        else:
            async with self._sem:
                try:
                    reply, meta = await asyncio.to_thread(HW.write_raw, prompt, model="sonnet",
                                                          log_path=G / "llm" / f"{k:03d}_sammo.json")
                    self._calls += 1 + int(meta.get("attempt") or 0)
                except Exception as e:                          # failed after the writer's retries: an empty
                    self._calls += 3                            # text, which the scorer rejects (score 0); raising
                    reply = ""                                  # would make SAMMO's error string the section text
                    log(type="llm_failed", k=k, why=str(e)[:300])
        return LLMResult(reply, costs=Costs(), request_text=prompt)


# ------------------------------------------------------------------------------------------------ mutators
def section_label(option):
    return "the instruction" if option is None else f'the description of the option "{option}"'


def rules_for(option):
    return BRIDGE.ctx["rules_instr"] if option is None else BRIDGE.ctx["rules_desc"]


def paraphrase_template(option):
    return ("Paraphrase the text below. The text is " + section_label(option) + " that a decision model reads; the "
            "model " + BRIDGE.ctx["domain"] + ". " + rules_for(option) + " Reply with the paraphrased text only.\n\n"
            "{{{{text}}}}")


class FocusedParaphrase(Paraphrase):
    """sammo.mutators.Paraphrase on one section; applicable only to option sections in the error focus."""

    def __init__(self, css_selector: str, rewrite_instructions: str, option: str | None = None):
        super().__init__(css_selector, rewrite_instructions=rewrite_instructions)
        self._option = option

    def applicable(self, candidate):
        return super().applicable(candidate) and focus_ok(candidate, self._option)


class RuledInduceInstructions(InduceInstructions):
    """sammo.mutators.InduceInstructions on the instruction section, its template plus the rules line; 5 random
    training (request, gold option) pairs per call (APE's n_incontext_subsamples)."""

    _FORWARD_GENERATION = None                                    # set in build_bag (needs the rule text)

    def __init__(self, css_selector: str, d_incontext: DataTable, template: str):
        super().__init__(css_selector, d_incontext)
        self._n_incontext_subsamples = N_INCONTEXT
        self._FORWARD_GENERATION = template


APO_INTRO = ("I'm trying to write a zero-shot classifier prompt for a decision model that <<DOMAIN>>. The prompt has "
             "one instruction and one description per option, each option shown as `name: description`.\n"
             "I am editing one part of it: <<LABEL>>.\n"
             "My current <<NOUN>> is: <PROMPT>{{{current}}}</PROMPT>\n"
             "But the classifier gets the following examples wrong<<INVOLVING>>:\n{{{errors}}}")
APO_GRADIENT = ("{{{intro}}}\nGive {{{num_gradients}}} reasons why the <<NOUN>> could have gotten these examples "
                "wrong. Wrap each reason with <START> and </START>.")
APO_EDIT = ("{{{intro}}}\nBased on these examples the problem with this <<NOUN>> is that:\n{{{gradient}}}\n\n"
            "Based on the above information, I wrote {{{steps_per_gradient}}} different improved <<NOUN>>s. <<RULES>>\n"
            "Each <<NOUN>> is wrapped with <START> and </START>.\nThe {{{steps_per_gradient}}} new <<NOUN>>s are:")


class SectionAPO(APO):
    """sammo.mutators.APO (gradient -> edit, <START> extraction, error sampling) on one named section, with the section
    named in the prompt, the text rules before the edit cue and, for an option, only errors involving it."""

    def __init__(self, css_selector: str, option: str | None = None, num_gradients: int = 2,
                 steps_per_gradient: int = 1, num_rewrites: int = 0, num_sampled_errors: int = 4,
                 minibatch_size: int | None = None):
        super().__init__(css_selector, None, num_rewrites=num_rewrites, num_sampled_errors=num_sampled_errors,
                         num_gradients=num_gradients, steps_per_gradient=steps_per_gradient,
                         minibatch_size=minibatch_size)
        self._option = option

    def applicable(self, candidate):
        return candidate.find_first(self._css_selector) is not None and focus_ok(candidate, self._option)

    def _fill(self, s):
        noun = "instruction" if self._option is None else "description"
        inv = "" if self._option is None else " (each involves this option, as the correct output or as the wrong one)"
        return (s.replace("<<DOMAIN>>", BRIDGE.ctx["domain"]).replace("<<LABEL>>", section_label(self._option))
                .replace("<<NOUN>>", noun).replace("<<INVOLVING>>", inv).replace("<<RULES>>", rules_for(self._option)))

    async def mutate(self, candidate, data, runner, n_mutations=1, random_state=42):
        match = candidate.find_first(self._css_selector)
        path = match.path + ".content"
        current = section_text(match.node)
        rng = random.Random(random_state)
        minibatch = data.sample(self._minibatch_size, seed=random_state) if self._minibatch_size else data
        pred = await candidate.arun(runner, minibatch, progress_callback=False)
        mistakes = self.objective(minibatch, pred).mistakes
        y_true, y_pred = minibatch.outputs.normalized_values(), pred.outputs.normalized_values()
        if self._option is not None:
            mistakes = [i for i in mistakes if self._option in (y_true[i], y_pred[i])]
        if not mistakes:
            return []
        idx = rng.sample(sorted(mistakes), min(self._n_sampled_errors, len(mistakes)))
        formatter = candidate.find_first("data_formatter").node
        errors = formatter.format_batch([minibatch.inputs.values[i] for i in idx], [y_true[i] for i in idx],
                                        [y_pred[i] for i in idx])
        intro = Template(self._fill(APO_INTRO), current=current, errors=errors)
        gradients = ExtractRegex(GenerateText(Template(self._fill(APO_GRADIENT), intro=intro,
                                                       num_gradients=self._n_gradients)), r"<START>(.*?)</START>")
        edited = ExtractRegex(ForEach("gradient", gradients, GenerateText(Template(
            self._fill(APO_EDIT), intro=intro, steps_per_gradient=self._n_steps_per_gradient))),
            r"<START>\s*(.*?)</START>", max_matches=self._n_steps_per_gradient)    # extraction outside ForEach:
        # inside it (APO's layout) SAMMO's scheduler also runs the edit GenerateText once without a gradient
        output = (await Output(edited).arun(runner)).outputs.raw_values[0].values_as_list()
        output = [" ".join(str(o).split()) for o in output if str(o).strip()]
        res = rng.sample(output, min(n_mutations, len(output)))
        action = "APO[instruction]" if self._option is None else "APO[option]"
        return [MutatedCandidate(action, pg.clone(candidate, override={path: r}), sampled_errors_idx=idx)
                for r in res]


def focus_ok(candidate, option):
    if option is None:
        return True
    return option in BRIDGE.focus(to_candidate(candidate))


class StudyBag(BagOfMutators):
    """sammo.mutators.BagOfMutators (uniform choice among applicable mutators, grouped calls), with the n == 1 path
    fixed, n capped by the proposals left under max_evals, and nothing once the search is stopped or the candidate
    breaks a rule."""

    def applicable(self, candidate):
        if BRIDGE.stop or cand_key(to_candidate(candidate)) in BRIDGE.rejected:
            return False
        return super().applicable(candidate)

    async def mutate(self, candidate, data, runner, n_mutations=1, random_state=None):
        left = MAX_EVALS - N_INITIAL - BRIDGE.issued - BRIDGE.in_flight
        n = min(n_mutations, left)
        if n <= 0 or not self.applicable(candidate):
            return []
        bag = [m for m in self._bag if m.applicable(candidate)]
        if not bag:
            return []
        BRIDGE.in_flight += n
        try:
            chosen = collections.Counter(random.Random(random_state).choices(bag, k=n))
            for mut in chosen:
                mut.objective = self._objective
            parts = await asyncio.gather(*(mut.mutate(candidate, data, runner, k, (random_state or 0) + i)
                                           for i, (mut, k) in enumerate(chosen.items())))
            out = sum(parts, [])[:n]
        finally:
            BRIDGE.in_flight -= n
        BRIDGE.issued += len(out)
        log(type="mutate", actions=[m.action for m in out], asked=n,
            focus=BRIDGE.focus(to_candidate(candidate)), bag=len(bag))
        return out


def build_bag(seed_program, names, d_train):
    induce_t = ("I gave a friend an instruction and five inputs. The friend read the instruction and\n"
                "wrote an output for every one of the inputs.\nHere are the input-output pairs:\n{{{examples}}}\n\n"
                "(The instruction follows these rules. " + BRIDGE.ctx["rules_instr"] + " Reply with the instruction "
                "only.)\nHere are the instructions that were given:\n")
    muts = [SectionAPO("#instruction", None, **APO_KW),
            FocusedParaphrase("#instruction", paraphrase_template(None)),
            RuledInduceInstructions("#instruction", d_train, induce_t)]
    for k, n in enumerate(names):
        muts += [SectionAPO(f"#opt{k}", n, **APO_KW), FocusedParaphrase(f"#opt{k}", paraphrase_template(n), n)]
    return StudyBag(seed_program, *muts, sample_for_init_candidates=False)


# ------------------------------------------------------------------------------------------------ run
def setup(n_fit, fit_seed):
    global BRIDGE
    ctx = study_context()
    names, train = ctx["names"], ctx["train"]
    fit_ids = list(train) if n_fit >= len(train) else sorted(random.Random(fit_seed).sample(train, n_fit))
    BRIDGE = Bridge(ctx, fit_ids)
    d_fit = DataTable([ctx["texts"][i] for i in fit_ids], [ctx["gold"][i] for i in fit_ids],
                      constants={"split": "train"})
    d_train = DataTable([ctx["texts"][i] for i in train], [ctx["gold"][i] for i in train],
                        constants={"split": "train"})
    d_val = DataTable(list(range(len(ctx["val"]))), constants={"split": "val"})   # ids only, never texts
    seed_prog = make_program(ctx["instr0"], ctx["seed"], names)
    return ctx, d_fit, d_train, d_val, seed_prog


def library_logging():
    G.mkdir(parents=True, exist_ok=True)
    h = logging.FileHandler(G / "library.log", encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    lg = logging.getLogger("sammo")
    lg.setLevel(logging.INFO)
    lg.addHandler(h)
    lg.propagate = False


def cmd_run(a):
    if (G / "result.json").exists() and not DRY:
        raise SystemExit(f"{G / 'result.json'} exists: this run is already finished")
    stub = a.llm == "stub" or (a.llm == "auto" and DRY)
    if stub and not DRY:
        raise SystemExit("the stub LLM is for dry runs only (set DOPT_DRY=1)")
    library_logging()
    ctx, d_fit, d_train, d_val, seed_prog = setup(a.n_fit, a.fit_seed)
    names = ctx["names"]
    runner = ClaudeRunner(stub=stub)
    bag = build_bag(seed_prog, names, d_train)
    opt = BeamSearch(runner, bag, objective, maximize=True, beam_width=BEAM_WIDTH, depth=DEPTH,
                     mutations_per_beam=MUT_PER_BEAM, n_initial_candidates=N_INITIAL, add_previous=True,
                     max_evals=MAX_EVALS)
    log(type="start", dry=DRY, stub=stub, sammo=SAMMO_VERSION, n_fit=len(d_fit), beam=BEAM_WIDTH, depth=DEPTH,
        mutations_per_beam=MUT_PER_BEAM, max_evals=MAX_EVALS, k_focus=K_FOCUS, k_best=K_BEST)
    t0 = time.time()
    err = ""
    try:
        opt.fit(d_fit)
    except BaseException as e:                                  # noqa: BLE001  (TaskGroup wraps errors)
        if isinstance(e, KeyboardInterrupt):
            raise
        import traceback
        subs = e.exceptions if isinstance(e, BaseExceptionGroup) else [e]
        err = "; ".join(f"{type(x).__name__}: {str(x)[:300]}" for x in subs)
        log(type="fit_error", why=err, tb="".join(traceback.format_exception(e))[-4000:])
        print(f"search ended with an error, continuing to the validation pick: {err}")
    fit = opt._state["fit"]
    if not fit:
        raise SystemExit(f"no candidate was evaluated ({err})")
    print(f"search: {len(fit) - N_INITIAL} proposals, {runner.n_calls} optimizer-LLM calls, "
          f"{(time.time() - t0) / 60:.1f} min; stop: {BRIDGE.stop_why or 'max_evals / depth'}")
    BRIDGE.stop = True                                          # no more mutations; validation still scores
    opt.validate(d_val, k_best=K_BEST)
    best = opt.best
    best_cand = to_candidate(best["candidate"])
    fit_best = max(fit, key=lambda r: r["objective"])
    rows = []
    for r in fit:
        c = to_candidate(r["candidate"])
        rows.append({"iteration": r.get("iteration"), "action": r.get("action"), "prev_actions": r.get("prev_actions"),
                     "fit_acc": r["objective"], "why": r.get("details", {}).get("why", ""),
                     "val_acc": (r.get("validation") or {}).get("objective"), "sha": cand_sha(c),
                     "changed": changed_sections(c, ctx)})
    (G / "fit_log.json").write_text(json.dumps({"rows": rows, "posteriors": {k: dict(v) for k, v in
                                    (opt._state.get("posteriors") or {}).items()}}, indent=1, ensure_ascii=False),
                                    encoding="utf-8")
    (G / "best.json").write_text(json.dumps(best_cand, indent=1, ensure_ascii=False), encoding="utf-8")
    val_acc = best["objective"]
    n_prop = len(fit) - N_INITIAL
    note = (f"SAMMO {SAMMO_VERSION} BeamSearch (beam {BEAM_WIDTH}, {MUT_PER_BEAM} mutations/beam, max_evals "
            f"{MAX_EVALS}); {n_prop} proposals on {len(d_fit)} fit items; pick = best val of top-{K_BEST} "
            f"(val {val_acc:.4f}; best fit {fit_best['objective']:.4f}); stop: {BRIDGE.stop_why or 'max_evals'}"
            + (f"; fit error: {err[:120]}" if err else ""))
    res = fw2("final", "--cand", str(G / "best.json"), "--llm-calls", str(runner.n_calls), "--note", note)
    log(type="final", val_acc=val_acc, proposals=n_prop, llm_calls=runner.n_calls, scorer_calls=BRIDGE.n_scorer_calls,
        items_scored=BRIDGE.items_scored, usd_used=BRIDGE.usd_used, result=res)
    print(json.dumps({"val_acc": val_acc, "proposals": n_prop, "llm_calls": runner.n_calls,
                      "scorer_calls": BRIDGE.n_scorer_calls, "fit_items_scored_uncached_or_cached": BRIDGE.items_scored,
                      "search_usd_used": BRIDGE.usd_used, "changed": changed_sections(best_cand, ctx)[:10],
                      "result": res, "minutes": round((time.time() - t0) / 60, 1)}, ensure_ascii=False))


def cmd_probe(a):
    """Prompt-format check with real Sonnet (3 calls) and the random scorer: one option APO (1 gradient, 1 edit) on
    the option with most seed errors, and one Paraphrase of the instruction; the texts are rule-checked."""
    if not DRY:
        raise SystemExit("probe needs DOPT_DRY=1 (random scorer, no decision-model calls)")
    library_logging()
    ctx, d_fit, d_train, d_val, seed_prog = setup(a.n_fit, a.fit_seed)
    runner = ClaudeRunner(stub=a.llm == "stub")

    async def go():
        pred = await seed_prog.arun(runner, d_fit, progress_callback=False)
        sc = objective(d_fit, pred)
        opt_name = BRIDGE.focus(to_candidate(seed_prog))[0]
        k = ctx["names"].index(opt_name)
        apo = SectionAPO(f"#opt{k}", opt_name, num_gradients=1, steps_per_gradient=1, num_rewrites=0)
        apo.objective = objective
        m1 = await apo.mutate(seed_prog, d_fit, runner, 1, 7)
        par = FocusedParaphrase("#instruction", paraphrase_template(None))
        m2 = await par.mutate(seed_prog, d_fit, runner, 1, 7)
        return sc, opt_name, m1, m2

    sc, opt_name, m1, m2 = sammo.utils.sync(go())
    print(f"seed fit acc (random scorer) {sc.score:.3f}; focus {BRIDGE.focus(to_candidate(seed_prog))}")
    for tag, muts in (("APO[option " + opt_name + "]", m1), ("Paraphrase[instruction]", m2)):
        for m in muts:
            c = to_candidate(m.candidate)
            chk = fw2("check", cand=c)
            print(f"\n{tag}: changed {changed_sections(c, ctx)}\n  instruction: {c['instruction']}\n"
                  f"  {opt_name}: {c['descriptions'][opt_name]}\n  rules check: {chk}")
        if not muts:
            print(f"\n{tag}: no mutation returned")
    print(f"\nSonnet calls: {runner.n_calls}; prompts and replies in {G / 'llm'}")


def main():
    for f in (sys.stdout, sys.stderr):                          # SAMMO's progress bars print block characters
        f.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "probe"])
    ap.add_argument("--ds", required=True, choices=DATASETS)
    ap.add_argument("--n-fit", type=int, default=500, help="training items every candidate is scored on (500 = all)")
    ap.add_argument("--fit-seed", type=int, default=0)
    ap.add_argument("--llm", choices=["auto", "stub", "sonnet"], default="auto",
                    help="auto: stub under DOPT_DRY=1, Sonnet otherwise; probe uses Sonnet unless 'stub'")
    a = ap.parse_args()
    configure(a.ds)
    {"run": cmd_run, "probe": cmd_probe}[a.cmd](a)


if __name__ == "__main__":
    main()
