"""TextGrad (Yuksekgonul et al., Nature 2025) through its library, `textgrad` 0.1.8, on one dataset with Jev 1.14.

Per step (30 steps): a 20-request training minibatch; trainable Variables = the instruction and the 2 options carrying
most of its errors (each error counts for its gold and its chosen option). The forward pass is a StringBasedFunction
that runs the decision model and returns the error report (each misrouted request with the chosen and the correct
option, their descriptions and p(correct)) as the loss; loss.backward gives one textual gradient per Variable and
TGD.step rewrites each one, with the text rules passed as TGD constraints. A rewritten field that breaks a rule is
reverted to its old text. After every step the candidate is scored on the 300 validation items and kept only if
validation accuracy holds or rises (the library's prompt-optimization recipe). The engine is Claude Sonnet through
headless Claude Code.

  python adapters/textgrad_adapter.py --ds b77        # DOPT_DRY=1 for the random scorer and stub writer
"""
from __future__ import annotations

import os

import _common
from _common import C


def run_textgrad(R):
    C.offline_libs()
    os.environ["TEXTGRAD_LOG_DIR"] = str(R.G / "textgrad_logs")
    import textgrad as tg
    from textgrad.engine import EngineLM

    class Engine(EngineLM):
        def __init__(self):
            self.model_string, self.is_multimodal, self.system_prompt = "claude-sonnet-headless", False, ""

        def generate(self, content, system_prompt=None, **kw):
            if not isinstance(content, str):
                raise NotImplementedError("text only")
            return R.raw(f"{system_prompt or self.system_prompt}\n\n{content}", "textgrad")

        def __call__(self, content, **kw):
            return self.generate(content, **kw)

    eng = Engine()
    tg.Variable.get_short_value = lambda self, n_words_offset=10: self.value   # show whole texts, not 10+10 words
    names, dom = R.names, R.D["domain"]
    desc, instr = dict(R.seed), R.instr0
    pv, _ = R.score(R.val, desc, instr, step="val")
    best_acc = R.acc(R.val, pv)
    R.log(type="seed", val_acc=best_acc)
    try:
        for t in range(C.STEPS):
            mb = [int(i) for i in R.rng.choice(R.train, size=C.MB_STEP, replace=False)]
            p, _ = R.score(mb, desc, instr, step="mb")
            opts = C.involved(R, mb, p)
            if not opts:
                R.log(type="step", it=t, why="no errors in minibatch")
                continue
            keymap = {f"option_{j}": names[c] for j, c in enumerate(opts)}
            v_instr = tg.Variable(instr, requires_grad=True,
                                  role_description="instruction the decision model reads before choosing an option")
            v_opt = {k: tg.Variable(desc[n], requires_grad=True,
                                    role_description=f'description of the option "{n}" that the decision model reads')
                     for k, n in keymap.items()}
            base = dict(desc)

            def forward(instruction, **kw):
                d = base | {keymap[k]: v.value for k, v in kw.items()}
                pp, gg = R.score(mb, d, instruction.value, step="mb")
                return C.error_report(R, mb, pp, gg, d)

            fn = tg.autograd.StringBasedFunction(
                forward, function_purpose=f"Runs a decision model {dom} on a minibatch of requests, given the "
                "instruction and the option descriptions, and reports which requests it routed to the wrong option.")
            opt = tg.TGD(parameters=[v_instr, *v_opt.values()], engine=eng,
                         constraints=["Option descriptions: " + C.RULES_DESC, "The instruction: " + C.RULES_INSTR])
            try:
                opt.zero_grad()
                loss = fn({"instruction": v_instr, **v_opt})
                loss.backward(eng)
                opt.step()
            except C.BudgetOut:
                raise
            except Exception as e:                               # e.g. a reply without <IMPROVED_VARIABLE> tags
                R.log(type="step", it=t, why=f"library error: {type(e).__name__}: {str(e)[:200]}")
                continue
            cand = dict(desc) | {n: C.keep_valid(R, desc[n], v_opt[k].value, C.MAXW) for k, n in keymap.items()}
            cand_i = C.keep_valid(R, instr, v_instr.value, C.INSTR_MAXW)
            desc, instr, best_acc = C.validate_or_revert(R, t, desc, instr, cand, cand_i, best_acc,
                                                         options=list(keymap.values()), loss=loss.value[:2000])
    except C.BudgetOut:
        R.log(type="stop", why="search budget")
    R.finish(desc, instr, val_acc=best_acc)


if __name__ == "__main__":
    _common.main("textgrad", run_textgrad, __doc__)
