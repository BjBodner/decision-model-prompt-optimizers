"""GEPA-2026: GEPA (Agrawal et al., ICLR 2026) with the library's 2026 additions, through `gepa` 0.1.4, with Jev 1.14.

Same as the plain GEPA adapter (gepa_adapter.py): components = the instruction + one per option, the reflective
dataset and per-component reflection prompt (GEPA's default template plus the text rules), the error-driven component
selector (the 2 options with most minibatch errors; the instruction every 4th proposal), Pareto candidate selection,
minibatch acceptance, full validation of accepted candidates, Claude Sonnet through headless Claude Code as the
reflection LM.

The 2026 changes (each a documented library feature or a published 2026 GEPA variant):
  1. Confidence-aware score: the library's ConfidenceAdapter scoring, `LinearBlendScoring()` with its defaults
     (incorrect 0; correct 1 if p(chosen) >= 0.5, else 0.3 + 0.7 * p/0.5), with p(chosen) = p(gold) from the decision
     model's returned probabilities. Plain GEPA scores 0/1.
  2. Parallel proposals: `SameParentSampling(4)` (best-of-N on one parent, a different minibatch per proposal) with
     the default `AllImprovements` selection.
  3. AdaGEPA-style weakness slots (Chen, Wang & Chen, arXiv 2609.39927): 5 of each 20-request minibatch are drawn
     from the training requests the most recently evaluated candidate misrouted; the other 15 come from GEPA's
     epoch-shuffled sampler.
  4. Budget: runs until the $3 search cap, with a 200-proposal (GEPA2026_MAX) and 6-hour safety stop.
     `cache_evaluation=True`.
  5. One repair retry: a proposed text that breaks a text rule is sent back once with the violation stated.
Final pick: GEPA's best candidate by validation score (the blended score); its validation accuracy is recorded too.
GEPA saves its state in <run>/gepa_state/, so a run stopped by hand can be finalized with adapters/gepa2026_finalize.py
(the paper's Banking77 run was stopped by the author after 4 iterations and 9 candidates and finalized that way).

  python adapters/gepa2026_adapter.py --ds b77          # DOPT_DRY=1 for the random scorer and stub writer
"""
from __future__ import annotations

import math
import os
import random
import re
import time
from collections import Counter

import _common
from _common import C
from decision_opt import score as S

FW = "gepa2026"
MB, WEAK = 20, 5
N_PAR = 4
MAX_PROPOSALS = int(os.environ.get("GEPA2026_MAX", "200"))
MAX_HOURS = 6.0


def run_gepa2026(R):
    import gepa
    from gepa.adapters.confidence_adapter.scoring import LinearBlendScoring
    from gepa.core.adapter import EvaluationBatch
    from gepa.strategies.batch_sampler import EpochShuffledBatchSampler
    from gepa.strategies.proposal_sampling import SameParentSampling
    from gepa.utils.stop_condition import MaxCandidateProposalsStopper

    names, gold = R.names, R.gold
    idx = {n: k for k, n in enumerate(names)}
    train_set = set(R.train)
    pos = {int(i): k for k, i in enumerate(R.train)}           # GEPA DataIds are positions in the trainset list
    blend = LinearBlendScoring()
    state = {"k": 0, "weak": [], "out": False, "t0": time.time()}

    class Adapter:
        propose_new_texts = None

        def evaluate(self, batch, candidate, capture_traces=False):
            items = [int(i) for i in batch]
            cand = {"instruction": candidate["instruction"], "descriptions": {n: candidate[n] for n in names}}
            out = S.score_candidate(R, cand, items, detail=True,
                                    split="train" if items[0] in train_set else "val")
            if not out["ok"]:
                why = out["why"]
                if out.get("budget_exhausted"):
                    state["out"] = True
                tr = [dict(i=i, pred=-1, pg=0.0, why=why) for i in items] if capture_traces else None
                return EvaluationBatch(outputs=[-1] * len(items), scores=[0.0] * len(items), trajectories=tr)
            pi = out["per_item"]
            pred = {i: idx.get(pi[i]["pred"], -1) for i in items}
            pg = {i: float(pi[i]["p_gold"]) for i in items}
            sc = [blend.score(pred[i] == gold[i], math.log(max(pg[i], 1e-12))) for i in items]
            if items[0] in train_set:                            # weakness pool for the batch sampler
                state["weak"] = [i for i in items if pred[i] != gold[i]]
            tr = [dict(i=i, pred=pred[i], pg=pg[i], why="") for i in items] if capture_traces else None
            return EvaluationBatch(outputs=[pred[i] for i in items], scores=sc, trajectories=tr)

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            desc = {n: candidate[n] for n in names}
            res = {}
            for comp in components_to_update:
                recs = []
                for t in eval_batch.trajectories:
                    i, p = t["i"], t["pred"]
                    if comp != "instruction" and names[gold[i]] != comp and (p < 0 or names[p] != comp):
                        continue
                    recs.append({"Inputs": {"request": R.texts[i]},
                                 "Generated Outputs": f"chosen option: {names[p] if p >= 0 else 'none'}",
                                 "Feedback": t["why"] or C.feedback_line(R, i, {i: p}, {i: t["pg"]}, desc)})
                res[comp] = recs or [{"Inputs": {}, "Generated Outputs": "", "Feedback": "No request in this "
                                      "minibatch involved this component."}]
            return res

    class WeakSlotSampler:
        """15 ids from GEPA's epoch-shuffled sampler + 5 recently misrouted training ids (AdaGEPA-style)."""

        def __init__(self):
            self.base = EpochShuffledBatchSampler(MB, rng=random.Random(0))
            self.rng = random.Random(1)

        def next_minibatch_ids(self, loader, st):
            ids = list(self.base.next_minibatch_ids(loader, st))
            pool = [pos[i] for i in state["weak"] if pos[i] not in ids]
            take = self.rng.sample(pool, min(WEAK, len(pool)))
            return ids[:MB - len(take)] + take

    def selector(st, trajectories, subsample_scores, candidate_idx, candidate):
        state["k"] += 1
        if state["k"] % 4 == 0:
            return ["instruction"]
        load_ = Counter()
        for t in trajectories:
            if t["pred"] != gold[t["i"]]:
                load_[names[gold[t["i"]]]] += 1
                if t["pred"] >= 0:
                    load_[names[t["pred"]]] += 1
        return [n for n, _ in load_.most_common(2)] or ["instruction"]

    head = (f"A decision model {R.D['domain']}. For each request it reads an instruction and every option, shown as "
            "`name: description`, and returns a probability for each option.\n\n")
    tmpl = {"instruction": head + "I gave the decision model the following instruction:\n```\n<curr_param>\n```\n\n"
            "The following are examples of task inputs, the model's response for each, and feedback on how the "
            "response could be better:\n```\n<side_info>\n```\n\nYour task is to write a new instruction for the "
            "model. Read the inputs and the feedback, infer what the model gets wrong and why, and include any "
            "generalizable strategy for choosing between options. " + C.RULES_INSTR +
            "\n\nProvide the new instruction within ``` blocks."}
    for n in names:
        tmpl[n] = (head + f'I gave the decision model the following description for the option "{n}":\n```\n'
                   "<curr_param>\n```\n\nThe following are examples of task inputs that involved this option, the "
                   "model's response for each, and feedback on how the response could be better:\n```\n<side_info>\n"
                   f'```\n\nYour task is to write a new description for the option "{n}". Read the inputs and the '
                   "feedback, identify what distinguishes this option from the options it is confused with, and "
                   "state it. " + C.RULES_DESC + "\n\nProvide the new description within ``` blocks.")

    fence = re.compile(r"```(?:[a-zA-Z]*\n)?(.*?)```", re.S)
    opt_of = re.compile(r'description for the option "([^"]+)"')

    def reflection_lm(prompt):
        """Sonnet's proposal, with one repair retry (the ProTeGi/EvoPrompt convention): if the proposed
        text breaks a rule, ask once more with the violation stated; a text that still breaks it scores 0 as before."""
        if isinstance(prompt, list):
            prompt = "\n\n".join(str(m.get("content", "")) for m in prompt)
        reply = R.raw(prompt, "reflect")
        m = fence.search(reply or "")
        if not m:
            return reply
        text = " ".join(m.group(1).split())
        o = opt_of.search(prompt)
        instr, desc = R.instr0, dict(R.seed)
        if o and o.group(1) in desc:
            desc[o.group(1)] = text
        else:
            instr = text
        why = S.violation(R, instr, desc)
        if not why:
            return reply
        R.log(type="repair", why=why)
        return R.raw(prompt + f"\n\nYour previous answer was:\n```\n{text}\n```\nIt breaks a rule: {why}. Rewrite it "
                     "so that it follows every rule (count the words), keeping what distinguishes the option. Provide "
                     "the new text within ``` blocks.", "repair")

    def budget_stop(st):
        return (state["out"] or R.used() >= C.SEARCH_CAP - 0.02
                or time.time() - state["t0"] > MAX_HOURS * 3600)

    seed = {"instruction": R.instr0} | dict(R.seed)
    res = gepa.optimize(seed_candidate=seed, trainset=list(R.train), valset=list(R.val), adapter=Adapter(),
                        reflection_lm=reflection_lm, reflection_prompt_template=tmpl, module_selector=selector,
                        batch_sampler=WeakSlotSampler(), sampling_strategy=SameParentSampling(N_PAR),
                        stop_callbacks=[MaxCandidateProposalsStopper(MAX_PROPOSALS), budget_stop],
                        cache_evaluation=True, run_dir=str(R.G / "gepa_state"), seed=0, display_progress_bar=False,
                        raise_on_exception=False, logger=C.FileLog(R.G / "library.log"))
    best = res.best_candidate
    cand = {"instruction": best["instruction"], "descriptions": {n: best[n] for n in names}}
    v = S.score_candidate(R, cand, list(R.val), detail=False, split="val")   # cached: no new calls
    S.register(R, cand, note="GEPA-2026: confidence blend score, SameParentSampling(4), 5 weakness slots per "
                             "minibatch of 20, error-driven selector, run to the search cap",
               llm_calls=R.n_llm, val_score=float(res.val_aggregate_scores[res.best_idx]),
               val_acc=v.get("accuracy"), chosen=int(res.best_idx), n_candidates=len(res.candidates),
               metric_calls=res.total_metric_calls, stopped_on_budget=state["out"])
    print(f"{FW}: best candidate {res.best_idx} of {len(res.candidates)}, val acc {v.get('accuracy')}")


if __name__ == "__main__":
    _common.main(FW, run_gepa2026, __doc__)
