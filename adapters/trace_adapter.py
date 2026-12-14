"""Trace with the OptoPrime optimizer (Cheng, Nie & Swaminathan, NeurIPS 2024) through its library, `trace-opt`
0.1.3.8 (import name `opto`), on one dataset with Jev 1.14.

Per step (30 steps): trainable nodes = the instruction and the 2 options carrying most of a 20-request minibatch's
errors; the decision model is a @trace.bundle operator returning the error report; optimizer.backward(output,
feedback) and one OptoPrime step (one LLM call) update all three nodes. A node whose new text breaks a rule is
reverted. Validation-and-revert after every step, as for TextGrad. The LLM is Claude Sonnet through headless Claude
Code. One library setting is changed: OptoPrime's format_str is made the identity, because otherwise any suggestion
containing the word "def" is dropped.

  python adapters/trace_adapter.py --ds b77           # DOPT_DRY=1 for the random scorer and stub writer
"""
from __future__ import annotations

import _common
from _common import C


def run_trace(R):
    C.offline_libs()
    from types import SimpleNamespace
    from opto import trace
    from opto.optimizers import OptoPrime
    import opto.optimizers.optoprime as _op
    _op.format_str = lambda s, mode=None: s
    names, dom = R.names, R.D["domain"]

    class LLM:
        def __call__(self, messages=None, response_format=None, max_tokens=None, **kw):
            text = R.raw("\n\n".join(str(m["content"]) for m in messages), "trace")
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    state = {}

    @trace.bundle()
    def decision_model_one(instruction, option_a):
        """Runs the decision model on the minibatch with this instruction and this description of option A (every
        other option keeps its current description). Returns a report of the requests routed to the wrong option."""
        d = state["desc"] | {state["names"][0]: option_a}
        pp, gg = R.score(state["mb"], d, instruction, step="mb")
        return C.error_report(R, state["mb"], pp, gg, d)

    @trace.bundle()
    def decision_model_two(instruction, option_a, option_b):
        """Runs the decision model on the minibatch with this instruction and these descriptions of options A and B
        (every other option keeps its current description). Returns a report of the requests routed to the wrong
        option."""
        d = state["desc"] | {state["names"][0]: option_a, state["names"][1]: option_b}
        pp, gg = R.score(state["mb"], d, instruction, step="mb")
        return C.error_report(R, state["mb"], pp, gg, d)

    desc, instr = dict(R.seed), R.instr0
    pv, _ = R.score(R.val, desc, instr, step="val")
    best_acc = R.acc(R.val, pv)
    R.log(type="seed", val_acc=best_acc)
    try:
        for t in range(C.STEPS):
            mb = [int(i) for i in R.rng.choice(R.train, size=C.MB_STEP, replace=False)]
            p, _ = R.score(mb, desc, instr, step="mb")
            opts = [names[c] for c in C.involved(R, mb, p)]
            if not opts:
                R.log(type="step", it=t, why="no errors in minibatch")
                continue
            state.update(desc=dict(desc), mb=mb, names=opts)
            n_i = trace.node(instr, name="instruction", trainable=True, description=f"Instruction a decision model "
                             f"{dom} reads before choosing an option. " + C.RULES_INSTR)
            n_o = [trace.node(desc[n], name=f"option_{'ab'[j]}", trainable=True, description=f'Description of the '
                              f'option "{n}" (option {"AB"[j]}). ' + C.RULES_DESC) for j, n in enumerate(opts)]
            try:
                out = (decision_model_one if len(n_o) == 1 else decision_model_two)(n_i, *n_o)
                opt = OptoPrime([n_i, *n_o], llm=LLM())
                opt.zero_feedback()
                opt.backward(out, "Every request in the minibatch should be routed to its correct option. Change the "
                             "instruction and the option descriptions so the misrouted requests are routed correctly, "
                             "without breaking the rules in each variable's description.\n\n" + out.data)
                opt.step()
            except C.BudgetOut:
                raise
            except Exception as e:
                R.log(type="step", it=t, why=f"library error: {type(e).__name__}: {str(e)[:200]}")
                continue
            cand = dict(desc) | {n: C.keep_valid(R, desc[n], n_o[j].data, C.MAXW) for j, n in enumerate(opts)}
            cand_i = C.keep_valid(R, instr, n_i.data, C.INSTR_MAXW)
            desc, instr, best_acc = C.validate_or_revert(R, t, desc, instr, cand, cand_i, best_acc, options=opts)
    except C.BudgetOut:
        R.log(type="stop", why="search budget")
    R.finish(desc, instr, val_acc=best_acc)


if __name__ == "__main__":
    _common.main("trace", run_trace, __doc__)
