# Tenant Profile

## Organization Profile

- Research tenant: optimizing the text a decision model reads when it routes a request to one of {{N_OPTIONS}}
  options (Banking77 customer-service intents). The pipeline is one step, `decide`.

## Security Environment Assumptions

- The decision model and the scorer run outside this workspace and are reached only through
  `code/run_eval.py`. There are no API keys in this workspace.

## Threat Model Focus

- Leakage: descriptions must not carry training requests or example requests (see the prompt contract).
- Overfitting: val accuracy is the only acceptance signal; val cases are never visible.

## Known Safe Patterns

- Contrastive boundaries between confusable options ("covers X; not Y, which is <other option>").
- Short, intent-level wording within 30 words.

## Tenant Terminology

- **Option**: one intent, shown to the decision model as `name: description`.
- **Instruction**: the one question the decision model is asked for every request.
- **Variant**: one complete prompt artifact (instruction plus all descriptions).
