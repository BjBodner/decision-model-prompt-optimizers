# {{TENANT}} tenant

## Purpose

Optimize the instruction and the {{N_OPTIONS}} option descriptions that a decision model reads when it picks the
Banking77 intent of a user request. One-step pipeline (`decide`), prompt level only.

## Status

Created {{DATE}} by the study's FAPO adapter. Baseline: `prompts/modules/decide/variant-001.md`.

## Quick Links

- Playbook (scope, budget, text rules): `docs/iteration-playbook.md`
- Eval commands: `docs/eval-operations.md`
- Prompt artifact format: `docs/prompt-contract.md`
- Train cases: `datasets/train.jsonl`
- Eval ledger: `evals/ledger.jsonl`

## Quick Run

```bash
{{PY}} tenants/{{TENANT}}/code/run_eval.py --variant tenants/{{TENANT}}/prompts/modules/decide/variant-001.md --split train
```

## Data Safety

- Train requests may be read but never copied into a variant.
- Val and held-out cases are not in this workspace.
