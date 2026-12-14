# Eval Operations

## Config Matrix

| Config | Split | Purpose |
|---|---|---|
| `configs/train.json` | train ({{TRAIN_DESC}}) | Variant screening and failure attribution (per-request results) |
| `configs/val.json` | val ({{N_VAL}} requests) | Acceptance check (aggregate accuracy only) |

Both configs point at the baseline variant. For a new variant, either pass `--variant` (preferred) or copy a config
to `configs/<variant>-<split>.json` and change `chain.config.prompt_paths.decide`.

## Standard Eval Commands

Run from the repository root, exactly in this form (other commands are not permitted in this workspace):

```bash
{{PY}} tenants/{{TENANT}}/code/run_eval.py --variant tenants/{{TENANT}}/prompts/modules/decide/variant-002.md --split train
{{PY}} tenants/{{TENANT}}/code/run_eval.py --variant tenants/{{TENANT}}/prompts/modules/decide/variant-002.md --split val
{{PY}} tenants/{{TENANT}}/code/run_eval.py --config tenants/{{TENANT}}/configs/train.json
{{PY}} tenants/{{TENANT}}/code/run_eval.py --status
```

The runner parses the variant, checks it, calls the study's scorer (the decision model; it is outside this
workspace), writes a run bundle and prints a short JSON summary: accuracy, the run directory, the current best
variant (by val accuracy), the variants used and the search budget left. `--status` prints the ledger summary
without scoring anything. A train eval takes a minute or two.

## Success Criteria

- `composite_score` per request is 100 if the decision model's top option is the gold option, else 0, so the mean
  composite score is accuracy (in %).
- Goal: the highest val accuracy within the variant and search budgets. No fixed target.

## Failure Triage

- Attribute failures only on train results (`results.jsonl`, `summary.md`, `attribution.json` of a train run).
- Each failure row gives the request, the gold option, the chosen option and p(gold). `summary.md` also lists the
  most confused (gold, chosen) pairs. Most failures are confusions between neighbouring options, which the
  descriptions of both options (and sometimes the instruction) can address.
- Val runs return accuracy only; there are no val cases to triage.

## Output Management

- Run bundles: `evals/<split>/<variant>-<split>-<k>/` with `cand.json` (the exact text scored), `run_config.json`,
  `summary.md`, and for train `results.jsonl` and `attribution.json`.
- `evals/ledger.jsonl` (written by the runner, do not edit) records every eval; final selection uses it.
- `evals/STOP` appears when the variant or search budget is exhausted; the runner then refuses new evals.
