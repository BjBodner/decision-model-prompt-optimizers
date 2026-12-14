"""MIPROv2 (Opsahl-Ong et al., EMNLP 2024) through `dspy` 3.5.0, zero-shot, instruction only, with Jev 1.14.

The program is one dspy.Predict whose signature instructions are the decision model's instruction; forward() calls the
decision model, not an LM, and the descriptions stay the one-line set. An instruction that breaks a text rule
predicts nothing (scores 0). Grounded proposals (data-, program- and tip-aware) from Claude Sonnet through headless
Claude Code; 10 instruction candidates; 30 Bayesian-optimization trials on 35-request minibatches with a full
validation pass every 5 trials; max_bootstrapped_demos = max_labeled_demos = 0 (no examples). The returned
instruction is scored on the 300 validation items.

  python adapters/mipro_adapter.py --ds b77           # DOPT_DRY=1 for the random scorer and stub writer
"""
from __future__ import annotations

import _common
from _common import C

MIPRO_CANDIDATES = 10


def run_mipro(R):
    import dspy
    from dspy.lm15 import Message, Response, TextPart, Usage
    names, gold = R.names, R.gold

    class Engine:
        def complete(self, request):
            txt = lambda ps: "".join(p.text for p in ps if isinstance(p, TextPart))   # noqa: E731
            sys_ = request.system if isinstance(request.system, str) else txt(request.system or ())
            body = "\n\n".join(f"[{m.role}]\n{txt(m.parts)}" for m in request.messages)
            text = R.raw(f"{sys_}\n\n{body}", "mipro")
            return Response(id=None, model="claude-sonnet-headless", message=Message.assistant([TextPart(text)]),
                            finish_reason="stop", usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0))

    class SonnetLM(dspy.BaseLM):
        def __init__(self):
            super().__init__(model="claude-sonnet-headless", temperature=1.0, max_tokens=4000, cache=False,
                             num_retries=0, engine=Engine())

    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
    lm = SonnetLM()
    dspy.configure(lm=lm)
    idx_of = {}
    for i in list(R.train) + list(R.val):
        idx_of.setdefault(R.texts[i], i)
    bad_seen = set()

    class DecisionProgram(dspy.Module):
        """The decision model: reads the instruction and every option description and picks one option."""

        def __init__(self):
            super().__init__()
            self.route = dspy.Predict(dspy.Signature("request -> option", R.instr0))

        def forward(self, request):
            instr = self.route.signature.instructions
            bad = R.bad_text(instr, C.INSTR_MAXW)
            if bad:                                              # a rule-breaking instruction scores zero
                if instr not in bad_seen:
                    bad_seen.add(instr)
                    R.log(type="rejected_instruction", why=bad, text=instr)
                return dspy.Prediction(option="")
            i = idx_of[request]
            p, _ = R.score([i], R.seed, instr, step="eval")
            return dspy.Prediction(option=names[p[i]] if p[i] >= 0 else "")

    def ex(i):
        return dspy.Example(request=R.texts[i], option=names[gold[i]]).with_inputs("request")

    def metric(example, pred, trace=None):
        return float(pred.option == example.option)

    tp = dspy.MIPROv2(metric=metric, prompt_model=lm, task_model=lm, auto=None, num_candidates=MIPRO_CANDIDATES,
                      max_bootstrapped_demos=0, max_labeled_demos=0, init_temperature=1.0, num_threads=8,
                      seed=20261225)
    R.score(R.val[:1], R.seed, R.instr0, step="eval")             # start the scorer before the threads do
    try:
        best = tp.compile(DecisionProgram(), trainset=[ex(i) for i in R.train], valset=[ex(i) for i in R.val],
                          num_trials=C.STEPS, minibatch=True, minibatch_size=35, minibatch_full_eval_steps=5)
        instr = best.route.signature.instructions
    except C.BudgetOut:
        R.log(type="stop", why="search budget")
        instr = R.instr0
    pv, _ = R.score(R.val, R.seed, instr, step="val")
    R.finish(dict(R.seed), instr, val_acc=R.acc(R.val, pv))


if __name__ == "__main__":
    _common.main("mipro", run_mipro, __doc__)
