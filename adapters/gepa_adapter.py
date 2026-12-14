"""GEPA (Agrawal et al., ICLR 2026) through its library, `gepa` 0.1.4, on one dataset with Jev 1.14.

Components: the instruction plus one component per option. Our code supplies only what the library asks for:
  * the adapter: evaluate() scores a candidate with the decision model (0/1 per item; a candidate that breaks a text
    rule, or a call past the search cap, scores 0 on every item), make_reflective_dataset() gives each component the
    minibatch items it is involved in (the instruction sees all; an option sees the items where it is the gold or the
    chosen option), with the feedback line naming the chosen and the correct option, their descriptions and
    p(correct);
  * the per-component reflection prompt: GEPA's default template with the task and the text rules added;
  * an error-driven component selector: the 2 options carrying most of the minibatch's errors, and the instruction
    alone on every 4th proposal (round-robin over 61-200 components would visit each option about once in 30
    proposals);
  * the reflection LM: Claude Sonnet through headless Claude Code.
Everything else is the library's default: Pareto candidate selection, minibatch acceptance, full validation of
accepted candidates, best candidate by validation score. Settings: 30 proposals, 20-request reflection minibatches,
500 training / 300 validation items, $3 search cap, seed 0.

  python adapters/gepa_adapter.py --ds b77            # DOPT_DRY=1 for the random scorer and stub writer
"""
from __future__ import annotations

from collections import Counter

import _common
from _common import C


def run_gepa(R):
    import gepa
    from gepa.core.adapter import EvaluationBatch
    from gepa.utils.stop_condition import MaxCandidateProposalsStopper

    names, gold = R.names, R.gold
    seed = {"instruction": R.instr0} | dict(R.seed)

    class Adapter:
        propose_new_texts = None

        def evaluate(self, batch, candidate, capture_traces=False):
            items = [int(i) for i in batch]
            why = C.candidate_violation(R, candidate)
            if not why:
                try:
                    pred, pg = R.score(items, {n: candidate[n] for n in names}, candidate["instruction"], step="eval")
                except C.BudgetOut:
                    why = "search budget exhausted"
            if why:
                R.log(type="eval_rejected", why=why, n=len(items))
                tr = [dict(i=i, pred=-1, pg=0.0, why=why) for i in items] if capture_traces else None
                return EvaluationBatch(outputs=[-1] * len(items), scores=[0.0] * len(items), trajectories=tr)
            sc = [1.0 if pred[i] == gold[i] else 0.0 for i in items]
            tr = [dict(i=i, pred=pred[i], pg=pg[i], why="") for i in items] if capture_traces else None
            return EvaluationBatch(outputs=[pred[i] for i in items], scores=sc, trajectories=tr)

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            desc = {n: candidate[n] for n in names}
            out = {}
            for comp in components_to_update:
                recs = []
                for t in eval_batch.trajectories:
                    i, p = t["i"], t["pred"]
                    if comp != "instruction" and names[gold[i]] != comp and (p < 0 or names[p] != comp):
                        continue
                    recs.append({"Inputs": {"request": R.texts[i]},
                                 "Generated Outputs": f"chosen option: {names[p] if p >= 0 else 'none'}",
                                 "Feedback": t["why"] or C.feedback_line(R, i, {i: p}, {i: t["pg"]}, desc)})
                out[comp] = recs or [{"Inputs": {}, "Generated Outputs": "", "Feedback": "No request in this "
                                      "minibatch involved this component."}]
            return out

    state = {"k": 0}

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
        return [n for n, _ in load_.most_common(C.K_OPT)] or ["instruction"]

    def reflection_lm(prompt):
        if isinstance(prompt, list):
            prompt = "\n\n".join(str(m.get("content", "")) for m in prompt)
        return R.raw(prompt, "reflect")

    def budget_stop(st):
        return R.used() >= C.SEARCH_CAP

    res = gepa.optimize(seed_candidate=seed, trainset=list(R.train), valset=list(R.val), adapter=Adapter(),
                        reflection_lm=reflection_lm, reflection_prompt_template=templates(R),
                        module_selector=selector, reflection_minibatch_size=C.MB_STEP,
                        stop_callbacks=[MaxCandidateProposalsStopper(C.STEPS), budget_stop],
                        run_dir=str(R.G / "gepa_state"), seed=0, display_progress_bar=False,
                        logger=C.FileLog(R.G / "library.log"))
    best = res.best_candidate
    R.finish({n: best[n] for n in names}, best["instruction"], val_acc=float(res.val_aggregate_scores[res.best_idx]),
             chosen=int(res.best_idx), n_candidates=len(res.candidates), metric_calls=res.total_metric_calls)


def templates(R):
    """GEPA's default reflection template per component, with the task and the text rules added."""
    head = (f"A decision model {R.D['domain']}. For each request it reads an instruction and every option, shown as "
            "`name: description`, and returns a probability for each option.\n\n")
    tmpl = {"instruction": head + "I gave the decision model the following instruction:\n```\n<curr_param>\n```\n\n"
            "The following are examples of task inputs, the model's response for each, and feedback on how the "
            "response could be better:\n```\n<side_info>\n```\n\nYour task is to write a new instruction for the "
            "model. Read the inputs and the feedback, infer what the model gets wrong and why, and include any "
            "generalizable strategy for choosing between options. " + C.RULES_INSTR +
            "\n\nProvide the new instruction within ``` blocks."}
    for n in R.names:
        tmpl[n] = (head + f'I gave the decision model the following description for the option "{n}":\n```\n'
                   "<curr_param>\n```\n\nThe following are examples of task inputs that involved this option, the "
                   "model's response for each, and feedback on how the response could be better:\n```\n<side_info>\n"
                   f'```\n\nYour task is to write a new description for the option "{n}". Read the inputs and the '
                   "feedback, identify what distinguishes this option from the options it is confused with, and "
                   "state it. " + C.RULES_DESC + "\n\nProvide the new description within ``` blocks.")
    return tmpl


if __name__ == "__main__":
    _common.main("gepa", run_gepa, __doc__)
