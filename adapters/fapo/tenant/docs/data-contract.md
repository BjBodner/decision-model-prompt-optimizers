# Data Contract

## Dataset Inventory

| Split | Location | Cases | Visible to the optimizer |
|---|---|---|---|
| train | `datasets/train.jsonl` | {{N_TRAIN}} | Yes: request text, gold option, and per-eval model choices |
| val | held by the scorer | {{N_VAL}} | Aggregate accuracy only |
| held-out / fresh | held by the scorer | - | Never |

## Case Schema

`datasets/train.jsonl`, one case per line, in FAPO's unified schema:

```json
{"case_id": "1234", "task_type": "intent_choice", "context": {"request": "<user request>"}, "expected": {"label": "<gold option name>"}, "metadata": {}}
```

## Label Taxonomy

The {{N_OPTIONS}} options are the intents listed in `prompts/modules/decide/variant-001.md` (Banking77 intents,
lower case with spaces). Exactly one is correct per request.

## Check Expectations

- `composite_score`: 100 if the chosen option equals `expected.label`, else 0.
- `score_breakdown.p_gold`: the decision model's probability for the gold option.

## Dataset Update Procedure

- The datasets are fixed by the study. Do not add, edit, or synthesize cases.
