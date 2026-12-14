"""ProTeGi / APO (Pryzant et al., EMNLP 2023, arXiv 2305.03495), re-implemented for a multi-field prompt.

The official code (microsoft/LMOps, prompt_optimization/, MIT, archived) handles one block of text for binary
classification. This file re-implements its loop (main.py, optimizers.ProTeGi, evaluators.UCBBandits) for our
candidate of 1 + K fields (instruction + K option descriptions). The decision model is scored only through
decision_opt.score; the optimizer LLM is Claude Sonnet through headless Claude Code.

Algorithm (paper Alg. 1-3, official expand_candidates / score_candidates):
  beam = {start set}
  repeat (until 30 expansions):
    for each beam prompt p (expansion = one optimizer step):
      score p on a random minibatch of 64 training requests; collect its errors
      n_gradients = 4 times: sample 4 errors -> the LLM gives 1 reason the prompt gets them wrong ("gradient")
      for each gradient: the LLM writes 1 edited prompt given the prompt, the 4 errors and the gradient
      Monte-Carlo successors: 2 paraphrases ("a variation ... keeping the semantic meaning") of every edited prompt
      and of p itself
      if more than 8 successors: keep a random 8 (max_expansion_factor, no reject_on_errors)
    pool = beam + all successors (deduplicated)
    UCB bandit selection: 8 rounds; each round pick 8 prompts by Q + c*sqrt(log t / N), score them on one shared
      random sample of 24 training requests; beam = top 4 by mean accuracy (tie-break: mean p(gold))
  final pick: the final beam member with the best validation accuracy (300 items; tie-break mean p(gold))

Settings (paper Sec. 3 / official main.py): beam_size 4, minibatch_size 64, n_gradients 4, errors_per_gradient 4,
gradients_per_error 1, steps_per_gradient 1, mc_samples_per_step 2, max_expansion_factor 8, evaluator UCB, eval_rounds
8, eval_prompts_per_round 8, c = 2.0 (the paper's value; the code's default is 1.0), 0/1 accuracy.

Deviations (and why):
  1. Gradients see the whole prompt, but each edit may rewrite only the fields involved in its error group: the
     instruction and the descriptions of the gold and the chosen option of those 4 errors (<= 9 fields). MC
     paraphrases of an edited prompt paraphrase the fields its edit changed; MC paraphrases of the parent paraphrase
     the field set of one randomly drawn error group.
  2. Steps: one step = one expansion of one beam prompt; 30 steps = round 1 (start set only) + 7 rounds of 4 + a
     ninth round that expands only the top beam prompt. The paper runs 6 rounds (21 expansions).
  3. Bandit budget: samples_per_eval 24 instead of the code's 32, so that a run fits the $3.00 search cap. Override
     with PROTEGI_SAMPLES_PER_EVAL.
  4. The final pick uses validation accuracy over the final beam.
  5. Output format: JSON objects instead of <START>/<END> tags; the prompts state the text rules. An edit or
     paraphrase that breaks a rule gets one retry with the violation stated; fields still breaking it are reverted;
     a successor with no valid change is dropped. Error examples show the gold and chosen options' descriptions and
     p(gold).
  6. Lazy MC generation: the random 8-of-N successor filter is drawn over successor slots before the paraphrases
     are written, and only the chosen paraphrases are generated (same distribution, fewer LLM calls).
  7. Budget: before each round the adapter checks that the search cap left covers the round's worst case (no cache
     hits at $0.15 per 1,000 calls, or 1.3 x the previous round's spend if larger) plus 1.5 x the final validation
     of the beam; otherwise it stops searching and goes to the final pick.

Every round's beam and pool are saved to <run>/rounds/round_NN.json, so a run stopped by hand can be finalized from
its last saved round with adapters/protegi_finalize.py (the paper's Banking77 run was stopped by the author in round
6 of 9 and finalized that way).

  python adapters/protegi_adapter.py --ds b77           # DOPT_DRY=1 for the random scorer and stub writer
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import _common
from _common import C
from decision_opt import score as S

FW = "protegi"
INSTR = "\x00instruction"                                        # field key of the instruction (never an option name)

# ---- ProTeGi settings (paper / official main.py unless marked)
BEAM = 4
MINIBATCH = 64
N_GRADIENTS = 4
ERRORS_PER_GRADIENT = 4
GRADIENTS_PER_ERROR = 1
STEPS_PER_GRADIENT = 1
MC_SAMPLES = 2
MAX_EXPANSION = 8
EVAL_ROUNDS = 8
EVAL_PROMPTS_PER_ROUND = 8
SAMPLES_PER_EVAL = int(os.environ.get("PROTEGI_SAMPLES_PER_EVAL", "24"))     # code default 32 (deviation 3)
UCB_C = 2.0                                                      # paper; code default 1.0
STEPS = C.STEPS                                                  # 30 expansions (deviation 2)
WORKERS = int(os.environ.get("PROTEGI_WORKERS", "4"))           # parallel optimizer-LLM calls
SCORE_THREADS = 2                                                # parallel scoring calls in a bandit round
USD_PER_CALL = 0.15 / 1000                                       # pre-round check only
SEED = 20261225


class Stop(Exception):
    pass


# ------------------------------------------------------------------------------------------------ candidates
def ckey(c):
    return hashlib.sha1(json.dumps([c["instruction"], sorted(c["descriptions"].items())],
                                   ensure_ascii=False).encode()).hexdigest()[:12]


def get(c, f):
    return c["instruction"] if f == INSTR else c["descriptions"][f]


def apply(c, changes):
    out = {"instruction": c["instruction"], "descriptions": dict(c["descriptions"])}
    for f, t in changes.items():
        if f == INSTR:
            out["instruction"] = t
        else:
            out["descriptions"][f] = t
    return out


def diff_from_seed(R, c):
    d = {n: t for n, t in c["descriptions"].items() if t != R.seed[n]}
    return {"instruction": c["instruction"] if c["instruction"] != R.instr0 else None, "descriptions": d}


def maxw(f):
    return C.INSTR_MAXW if f == INSTR else C.MAXW


def label(f):
    return "instruction" if f == INSTR else f


# ------------------------------------------------------------------------------------------------ prompts
def context(R):
    return (f"A decision model {R.D['domain']}. For each request it reads an instruction and every option, shown as "
            "`name: description`, and picks the one option the request belongs to.")


def full_prompt(R, c):
    lines = [f'Instruction: "{c["instruction"]}"', "Options (name: description):"]
    lines += [f"{k + 1}. {n}: {c['descriptions'][n]}" for k, n in enumerate(R.names)]
    return "\n".join(lines)


def error_string(R, c, errs):
    out = []
    for k, e in enumerate(errs):
        ch = e["chosen"]
        chd = f' (description: "{c["descriptions"][ch]}")' if ch in c["descriptions"] else ""
        out.append(f"## Example {k + 1}\nRequest: \"{e['request']}\"\nCorrect option: {e['gold']} (description: "
                   f"\"{c['descriptions'][e['gold']]}\")\nThe model chose: {ch}{chd}; p(correct option) "
                   f"{e['p_gold']:.2f}")
    return "\n\n".join(out)


def field_block(c, fields):
    """Editable fields: the instruction on its own line, then one '- name: description' line per option."""
    lines = []
    if INSTR in fields:
        lines.append(f'Instruction (current): "{c["instruction"]}"')
    lines += [f"- {f}: {c['descriptions'][f]}" for f in fields if f != INSTR]
    return "\n".join(lines)


def rules():
    return C.RULES_DESC + " " + C.RULES_INSTR


def gradient_prompt(R, c, estr):
    return (f"I'm trying to write a zero-shot classifier prompt. {context(R)}\n\n"
            f"My current prompt is:\n{full_prompt(R, c)}\n\n"
            f"But this prompt gets the following examples wrong:\n\n{estr}\n\n"
            f"Give {GRADIENTS_PER_ERROR} reason why the prompt could have gotten these examples wrong. Refer to the "
            "instruction or to specific option descriptions.\n\n"
            'Reply with JSON only: {"reason": "..."}')


def edit_prompt(R, c, estr, grad, fields):
    return (f"I'm trying to write a zero-shot classifier prompt. {context(R)}\n\n"
            f"Fields you may rewrite (every other option keeps its current description):\n{field_block(c, fields)}\n\n"
            f"My current prompt is:\n{full_prompt(R, c)}\n\n"
            f"But it gets the following examples wrong:\n\n{estr}\n\n"
            f"Based on these examples the problem with this prompt is that {grad}\n\n"
            f"Based on the above information, write {STEPS_PER_GRADIENT} improved prompt by rewriting some of the "
            "fields listed at the top (the instruction and/or those option descriptions only).\n\n" + rules() +
            "\n\nReply with JSON only: {\"instruction\": <the new instruction, or null to keep it>, \"descriptions\": "
            "{\"<option name>\": \"<new description>\"}}, with one entry for each listed option you rewrite.")


def paraphrase_prompt(R, c, fields):
    has_i = INSTR in fields
    return ("Generate a variation of the following prompt fields while keeping the semantic meaning. "
            f"{context(R)} Rewrite every field below.\n\n{field_block(c, fields)}\n\n" + rules() +
            "\n\nReply with JSON only: {\"instruction\": " +
            ("<the new instruction>" if has_i else "null") +
            ", \"descriptions\": {\"<option name>\": \"<new description>\"}}, with one entry for each listed option.")


# ------------------------------------------------------------------------------------------------ LLM calls
def parse(R, obj, fields):
    """{field: text} for the allowed fields the reply sets (option names matched exactly, else case-insensitively)."""
    out = {}
    if not isinstance(obj, dict):
        return out
    if INSTR in fields:
        t = obj.get("instruction")
        if isinstance(t, str) and t.strip() and t.strip().lower() != "null":
            out[INSTR] = " ".join(t.split())
    desc = obj.get("descriptions")
    if isinstance(desc, dict):
        low = {f.lower().strip(): f for f in fields if f != INSTR}
        for k, v in desc.items():
            f = k if k in fields and k != INSTR else low.get(str(k).lower().strip())
            if f and isinstance(v, str) and v.strip():
                out[f] = " ".join(v.split())
    return out


def ask_fields(R, prompt, tag, c, fields):
    """One writer call (+ one retry if a field breaks a text rule); returns the valid changed fields or None."""
    def once(p):
        try:
            return parse(R, R.llm(p, tag), fields)
        except Exception as e:                                   # headless writer gave up
            R.log(type="llm_error", tag=tag, why=f"{type(e).__name__}: {str(e)[:300]}")
            return None
    ch = once(prompt)
    if ch is None:
        return None
    bad = {f: R.bad_text(t, maxw(f)) for f, t in ch.items()}
    bad = {f: b for f, b in bad.items() if b}
    if bad:
        msg = "; ".join(f"{label(f)}: {b}" for f, b in bad.items())
        ch2 = once(prompt + f"\n\nYour previous answer was rejected: {msg}. Reply again, fixing this.")
        if ch2:
            ch = ch2
    ch = {f: C.keep_valid(R, get(c, f), t, maxw(f)) for f, t in ch.items()}
    ch = {f: t for f, t in ch.items() if t != get(c, f)}
    return ch or None


def gradient(R, c, estr):
    try:
        obj = R.llm(gradient_prompt(R, c, estr), "gradient")
    except Exception as e:
        R.log(type="llm_error", tag="gradient", why=f"{type(e).__name__}: {str(e)[:300]}")
        return None
    g = " ".join(str((obj or {}).get("reason") or "").split())
    return g or None


# ------------------------------------------------------------------------------------------------ expansion
def scored(R, cand, items, detail):
    res = S.score_candidate(R, cand, [int(i) for i in items], detail=detail)
    if res.get("budget_exhausted"):
        raise Stop(res.get("why", "search budget exhausted"))
    return res


def expand(R, parent, rng, pool, rnd, k):
    """One ProTeGi expansion (one optimizer step): minibatch errors -> gradients -> edits -> MC paraphrases."""
    mb = rng.choice(R.train, size=MINIBATCH, replace=False)
    res = scored(R, parent, mb, detail=True)
    if not res["ok"]:
        R.log(type="expansion", round=rnd, k=k, parent=ckey(parent), why=res.get("why"))
        return []
    errs = res["errors"]
    if not errs:
        R.log(type="expansion", round=rnd, k=k, parent=ckey(parent), why="no errors in minibatch", mb_acc=res["accuracy"])
        return []
    groups = [[errs[j] for j in rng.choice(len(errs), size=min(len(errs), ERRORS_PER_GRADIENT), replace=False)]
              for _ in range(N_GRADIENTS)]
    fsets = []
    for g in groups:
        fs = [INSTR]
        for e in g:
            for n in (e["gold"], e["chosen"]):
                if n in parent["descriptions"] and n not in fs:
                    fs.append(n)
        fsets.append(fs)
    estrs = [error_string(R, parent, g) for g in groups]
    grads = list(pool.map(lambda j: gradient(R, parent, estrs[j]), range(N_GRADIENTS)))
    todo = [j for j in range(N_GRADIENTS) if grads[j]]
    chs = list(pool.map(lambda j: ask_fields(R, edit_prompt(R, parent, estrs[j], grads[j], fsets[j]), "edit",
                                             parent, fsets[j]), todo))
    edits = [(j, ch) for j, ch in zip(todo, chs) if ch]
    # Monte-Carlo successors: sections = every valid edit (its changed fields) + the parent (one group's fields)
    sections = [(apply(parent, ch), list(ch)) for _, ch in edits]
    sections.append((parent, fsets[int(rng.integers(len(fsets)))]))
    slots = [("edit", e) for e in range(len(edits))] + [("mc", s) for s in range(len(sections))
                                                         for _ in range(MC_SAMPLES)]
    pick = sorted(rng.choice(len(slots), size=min(MAX_EXPANSION, len(slots)), replace=False).tolist())
    chosen = [slots[i] for i in pick]
    out = [sections[e][0] for kind, e in chosen if kind == "edit"]
    mc = [s for kind, s in chosen if kind == "mc"]

    def para(s):
        base, fs = sections[s]
        ch = ask_fields(R, paraphrase_prompt(R, base, fs), "paraphrase", base, fs)
        return apply(base, ch) if ch else None
    out += [c for c in pool.map(para, mc) if c]
    seen, succ = {ckey(parent)}, []
    for c in out:
        if ckey(c) not in seen:
            seen.add(ckey(c))
            succ.append(c)
    R.log(type="expansion", round=rnd, k=k, parent=ckey(parent), mb_acc=res["accuracy"], n_errors=len(errs),
          gradients=grads, edit_fields=[[label(f) for f in ch] for _, ch in edits], n_slots=len(slots),
          n_mc=len(mc), successors=[ckey(c) for c in succ])
    return succ


# ------------------------------------------------------------------------------------------------ bandit selection
def select(R, cands, rng, rnd):
    """UCB bandit (official evaluators.UCBBandits, mode 'ucb'): returns candidate indices ranked by mean accuracy
    (tie-break mean p(gold)) and per-candidate stats. Raises Stop on budget exhaustion."""
    n = len(cands)
    counts, acc_sum, pg_sum = np.zeros(n), np.zeros(n), np.zeros(n)
    m = min(EVAL_PROMPTS_PER_ROUND, n)
    stop = None
    with ThreadPoolExecutor(SCORE_THREADS) as ex:
        for t in range(EVAL_ROUNDS):
            if counts.sum() == 0:
                pick = rng.choice(n, size=m, replace=False).tolist()
            else:
                mean = np.where(counts > 0, acc_sum / np.maximum(counts, 1e-9), 0.0)
                ucb = mean + UCB_C * np.sqrt(np.log(t) / (counts + 1e-3))
                pick = np.argsort(-ucb, kind="stable")[:m].tolist()
            items = rng.choice(R.train, size=SAMPLES_PER_EVAL, replace=False)
            futs = [(c, ex.submit(S.score_candidate, R, cands[c], [int(i) for i in items], False)) for c in pick]
            for c, fu in futs:
                res = fu.result()
                if res.get("budget_exhausted"):
                    stop = res.get("why")
                    continue
                a, p = (res["accuracy"], res["mean_p_gold"]) if res["ok"] else (0.0, 0.0)
                counts[c] += SAMPLES_PER_EVAL
                acc_sum[c] += a * SAMPLES_PER_EVAL
                pg_sum[c] += p * SAMPLES_PER_EVAL
            if stop:
                break
    mean = np.where(counts > 0, acc_sum / np.maximum(counts, 1e-9), 0.0)
    pgm = np.where(counts > 0, pg_sum / np.maximum(counts, 1e-9), 0.0)
    order = sorted(range(n), key=lambda c: (mean[c], pgm[c]), reverse=True)
    stats = [dict(key=ckey(cands[c]), n=int(counts[c]), acc=round(float(mean[c]), 4), p_gold=round(float(pgm[c]), 4))
             for c in order]
    if stop:
        raise Stop(stop)
    return order, stats


# ------------------------------------------------------------------------------------------------ the run
def settings():
    return dict(beam=BEAM, minibatch=MINIBATCH, n_gradients=N_GRADIENTS, errors_per_gradient=ERRORS_PER_GRADIENT,
                gradients_per_error=GRADIENTS_PER_ERROR, steps_per_gradient=STEPS_PER_GRADIENT,
                mc_samples_per_step=MC_SAMPLES, max_expansion_factor=MAX_EXPANSION, evaluator="ucb", ucb_c=UCB_C,
                eval_rounds=EVAL_ROUNDS, eval_prompts_per_round=EVAL_PROMPTS_PER_ROUND,
                samples_per_eval=SAMPLES_PER_EVAL, steps=STEPS, search_cap=C.SEARCH_CAP)


def run_protegi(R):
    rng = np.random.default_rng(SEED)
    seed = S.seed_candidate(R)
    R.log(type="settings", settings=settings())
    (R.G / "rounds").mkdir(exist_ok=True)
    beam, steps, rnd, stopped, seed_val, history = [seed], 0, 0, None, None, []
    reserve = 1.5 * BEAM * len(R.val) * USD_PER_CALL                # final validation of the beam, with a margin
    last_spend = 0.0
    with ThreadPoolExecutor(WORKERS) as pool:
        try:
            seed_val = scored(R, seed, R.val, detail=False).get("accuracy")
            R.log(type="seed", val_acc=seed_val)
            while steps < STEPS:
                rnd += 1
                n_exp = min(len(beam), STEPS - steps)
                worst = (n_exp * MINIBATCH + EVAL_ROUNDS * EVAL_PROMPTS_PER_ROUND * SAMPLES_PER_EVAL) * USD_PER_CALL
                worst = max(worst, 1.3 * last_spend)                 # longer texts cost more per call
                b0 = S.budget(R)
                left = b0["search_usd_left"]
                if left < worst + reserve:
                    stopped = f"round {rnd}: ${left:.3f} left < ${worst:.3f} worst case + ${reserve:.3f} final validation"
                    break
                t0 = time.time()
                succ = []
                for k in range(n_exp):
                    succ += expand(R, beam[k], np.random.default_rng([SEED, rnd, k]), pool, rnd, k)
                    steps += 1
                cands, seen = [], set()
                for c in beam + succ:
                    if ckey(c) not in seen:
                        seen.add(ckey(c))
                        cands.append(c)
                if len(cands) == 1:
                    order, stats = [0], [dict(key=ckey(cands[0]), n=0, acc=None, p_gold=None)]
                else:
                    order, stats = select(R, cands, rng, rnd)
                beam = [cands[c] for c in order[:BEAM]]
                rec = dict(round=rnd, steps=steps, n_expanded=n_exp, n_successors=len(succ), pool=len(cands),
                           beam=stats[:BEAM], minutes=round((time.time() - t0) / 60, 1), budget=S.budget(R))
                last_spend = rec["budget"]["search_usd_used"] - b0["search_usd_used"]
                history.append(rec)
                R.log(type="round", **rec)
                C.jwrite(R.G / "rounds" / f"round_{rnd:02d}.json",
                         dict(rec, ranking=stats, candidates={ckey(c): diff_from_seed(R, c) for c in cands}))
                print(f"round {rnd}: {steps} steps, pool {len(cands)}, beam "
                      f"{[(s['key'], s['acc']) for s in stats[:BEAM]]}, {R.n_llm} Sonnet calls, "
                      f"search ${S.budget(R)['search_usd_used']:.3f}", flush=True)
        except Stop as e:
            stopped = f"round {rnd}: {e}"
    if stopped:
        R.log(type="stop", why=stopped)
        print("stopped:", stopped, flush=True)
    # final pick: best validation accuracy among the final beam (tie-break mean p(gold))
    vals = []
    for c in beam:
        res = S.score_candidate(R, c, list(R.val), detail=False)
        if res.get("budget_exhausted"):
            stopped = (stopped + "; " if stopped else "") + "final validation: " + res.get("why", "")
            break
        if res["ok"]:
            vals.append((res["accuracy"], res["mean_p_gold"], c))
    if vals:
        val_acc, val_pg, best = max(vals, key=lambda v: (v[0], v[1]))
    else:                                                        # cap hit: the bandit's top prompt, no validation
        val_acc, val_pg, best = None, None, beam[0]
    beam_val = [dict(key=ckey(c), val_acc=a, val_p_gold=p) for a, p, c in vals]
    R.log(type="final", best=ckey(best), val_acc=val_acc, beam_val=beam_val)
    C.jwrite(R.G / "best.json", best)
    note = (f"ProTeGi (Pryzant et al., EMNLP 2023) re-implemented: {steps} expansions over {rnd} rounds, beam "
            f"{BEAM}, UCB selection (c={UCB_C}, {EVAL_ROUNDS}x{EVAL_PROMPTS_PER_ROUND}x{SAMPLES_PER_EVAL}); gradients "
            "and edits routed to the instruction and the error options' descriptions"
            + (f"; stopped early: {stopped}" if stopped else ""))
    return S.register(R, best, note=note, llm_calls=R.n_llm, val_acc=val_acc, val_p_gold=val_pg,
                      seed_val_acc=seed_val, beam_val=beam_val, steps=steps, rounds=rnd, stopped=stopped,
                      settings=settings(), history=history, best_key=ckey(best))


if __name__ == "__main__":
    _common.main(FW, run_protegi, __doc__)
