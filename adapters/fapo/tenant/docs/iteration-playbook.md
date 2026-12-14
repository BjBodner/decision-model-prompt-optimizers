# Iteration Playbook

## Prerequisites
- Global references:
  - `docs/processes/prompt-iteration-loop.md`
- The baseline (`prompts/modules/decide/variant-001.md`) has already been evaluated on train and val; see
  `evals/ledger.jsonl` and the run bundles under `evals/`.
- Evals run only through the tenant eval runner (see `docs/eval-operations.md`). There is no K8s, no
  `hephaestus.cli eval` and no provider key for this tenant: the runner calls the study's scorer.

## Iteration Loop
1. Follow the global iteration loop from `docs/processes/prompt-iteration-loop.md`, driven by the `optimization` agent.
2. After each train eval, run step attribution on that run's `results.jsonl` (the runner has already written the
   rule-based attribution to `attribution.json` in the run directory) and cluster the train failures.
3. Write one new variant per change, cloned from the current best variant: `prompts/modules/decide/variant-NNN.md`
   (next free number). Never edit an existing variant.
4. Have the `variant-reviewer` subagent check it (scope, leakage, the text rules below) before any eval.
5. Evaluate the variant on train. If its train accuracy is at least the current best variant's train accuracy
   (train screen), also evaluate it on val; otherwise reject it without a val eval. Keep (accept) the variant only if its val accuracy is strictly higher than the current best
   variant's val accuracy. The current best is printed by the eval runner after every eval.
6. Record every cycle in `docs/iteration-memory.jsonl` and `docs/change-log.md`.
7. Run evals one at a time (the runner serializes them anyway).

## Data Hygiene

| Split | File | Access Level |
|-------|------|-------------|
| **Train** | `datasets/train.jsonl` ({{N_TRAIN}} requests) | **Full access.** Requests, gold labels, the model's choices, p(gold) and confused pairs. Use for all failure analysis and variant design. |
| **Val** | not on disk ({{N_VAL}} requests) | **Aggregate accuracy only**, returned by the runner. There are no val cases to inspect. |
| **Test / held-out** | not available | Never used by this loop. |

1. All failure analysis and variant design must use **train** results only.
2. Val is used only to accept or reject a variant by its aggregate accuracy.
3. If val regresses, re-analyze train failures; there is nothing else to look at.

## Budget
- **Variant budget: at most {{MAX_VARIANTS}} new variants** (variant-002 onward) scored by the runner.
- **Search budget:** every train or val eval spends decision-model budget (about {{USD_TRAIN}} per train eval and
  {{USD_VAL}} per val eval, less when cached). The runner prints the budget left after every eval and refuses
  further evals once it is exhausted (`evals/STOP` exists). When that happens, stop and report.
- Every eval is expensive: every variant needs a clear hypothesis tied to a train failure cluster.

### Scope Constraint

**Allowed pattern**: `tenants/{{TENANT}}/prompts/modules/decide/variant-*.md`

The optimization agent must **only** create new prompt variant files matching the allowed pattern (plus the exempt
operational files: eval configs under `configs/`, `docs/iteration-memory.jsonl`, `docs/change-log.md`). It must
**not** change any of the following:

- Option names, the number of options, or their order (the decision model shuffles option order itself)
- The decision model, its settings, or how it is called (`code/run_eval.py`, `code/eval_settings.json`)
- The scorer, the datasets, the chain stub, or any other tenant doc
- Anything outside `tenants/{{TENANT}}/`

### Text Rules (enforced by the scorer; a violating variant scores nothing and is rejected)
- **Instruction:** at most 150 words.
- **Each option description:** at most 30 words. Say what the option covers and, where useful, what it does not.
- **No example requests:** never list, quote or paraphrase example user requests (no "e.g. 'I lost my card'"),
  and no few-shot examples, synthetic or not. Describe intents, not utterances.
- **No copying training requests:** no 5 consecutive words taken from any training request.
- Plain text only, one line per option, no markdown inside descriptions.
- General rules only: no clause that targets a single training request.

## Chain-Level Optimization Scope

The optimization agent reads this section to determine allowed optimization levels.

- **Prompt changes**: In-scope. Only the instruction and the 77 option descriptions in
  `prompts/modules/decide/variant-*.md`. Any single variant may change the instruction, one description, or several
  descriptions, as long as it addresses one failure cluster (one focused change).
- **Skill changes**: NOT in-scope. The tenant is not agentic and has no skills.
- **Parameter changes**: NOT in-scope. The decision model and its settings are fixed.
- **Structural changes**: NOT in-scope. The pipeline is one fixed step (`decide`).

## Stop Criteria
- There is no target score: the goal is the highest val accuracy.
- Stop when the variant budget or the search budget is exhausted, or when the prompt level is exhausted
  (3 consecutive variants without improvement **and** the strategy ladder in the optimization agent fully tried).

## Regression Prevention
- Accept only on strictly higher val accuracy than the current best; branch every new variant from the current best.
- Keep every description within the text rules; the reviewer blocks violations before any eval.

## Lessons Logging
- Append one JSON record per cycle to `docs/iteration-memory.jsonl` with at least: `level`, `variant`, `parent`,
  `hypothesis`, `cluster`, `train_score`, `val_score` (if run), `decision` (`accepted` | `rejected`), `notes`.
- Add a short dated entry per variant to `docs/change-log.md`.
