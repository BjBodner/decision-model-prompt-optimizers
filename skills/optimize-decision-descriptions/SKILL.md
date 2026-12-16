---
name: optimize-decision-descriptions
description: Optimize the instruction and option descriptions of a decision model (an LLM router, tool selector, intent classifier or any API that takes an instruction plus a list of `name: description` options and returns a probability per option) with the open prompt optimizers wired up in the decision-model-prompt-optimizers repository (GEPA, GEPA-2026, TextGrad, Trace/OptoPrime, MIPROv2, ProTeGi, EvoPrompt, SAMMO, ReAPO, FAPO). Use when the user asks to "optimize my router's / tool selector's / intent classifier's option descriptions", "improve my tool or intent descriptions with labelled data", "run GEPA / TextGrad / ReAPO / FAPO on my decision model", or to convert their options and labelled requests into this repo's dataset format, split them, dry-run the adapters, run an optimizer under a budget cap, score a held-out set or connect another decision model. It follows the paper's ten-point checklist and asks before any paid call.
---

# Optimize decision-model descriptions

The repository (paper "Prompt Optimization for Decision Models", arXiv 2612.23206) connects ten prompt optimizers to a
decision model through one shared scorer (`decision_opt/`). This skill takes the user's own options and labelled
requests through the paper's ten-point checklist (README.md) to a final, held-out-scored set of descriptions.

## Ground rules

- **Ask before anything paid or downloaded.** Decision-model calls cost money (OpenRouter by default), and the
  optimizer LLM is Claude Sonnet through the user's Claude Code login (`claude -p`, `decision_opt/writer.py`). Before
  every real run or scoring call, state the command, the cap and the rough cost, and wait for a yes. Cloning the repo
  or an upstream optimizer (ReAPO, FAPO) is a download: ask first.
- **Never put keys in files or chat.** The user writes the key into a file outside the repository themselves; pass
  only its path as `OPENROUTER_API_KEY_FILE`. The scorer reads keys at call time and never writes them to the cache,
  ledger or logs.
- **Keep the user's requests private.** `items.local.json` holds their texts; keep the data folder outside the repo
  (via `DOPT_DATA`) or rely on the existing `.gitignore` entry `data/*/items.local.json`.
- **Held-out items are never used while optimizing.** Do not read them to write descriptions, and do not re-split
  after looking at scores.

## 0. Locate the repository

Work from a clone of `github.com/BjBodner/decision-model-prompt-optimizers` (the folder with `decision_opt/`,
`adapters/`, `tests/run_dry.py`). If the user has none, offer to clone it (ask first). Install (Python 3.12):
`requirements/core.txt` for the scorer and data tools; `requirements/libraries.txt` for GEPA, TextGrad, Trace,
MIPROv2, ProTeGi and GEPA-2026; EvoPrompt and SAMMO need their own environments (`requirements/evoprompt.txt`,
`requirements/sammo.txt`); ReAPO and FAPO need upstream clones at the commits in README.md (`REAPO_ROOT`,
`FAPO_ROOT`). Commands below are bash; in PowerShell set variables with `$env:NAME = "value"`. On Windows use `python`.

## 1. Collect the user's decision task (checklist points 1 and 9)

Ask for, or find in their code:

- the **instruction** (one question, e.g. "Which tool should the assistant use for this user request?");
- every **option name** with its current **description**. Names stay fixed; the instruction and descriptions are the
  editable fields (point 1);
- **labelled requests**: request text plus the option name that is correct for it. More is better: the paper used 500
  training, 300 validation and 1,000 held-out items per dataset.

**Describe the options first.** If options have no descriptions, draft one plain sentence per option (what it
covers, and where useful what it does not), at most 30 words, with no example requests, and have the user correct
them. In the paper one sentence per option gained +3.5 points of held-out accuracy over bare names on Jev, more
than GEPA, Trace, TextGrad or MIPROv2 then added on top of it. This one-line set is the start every optimizer
shares (point 9).

Write two input files:

```json
// options.json
{"instruction": "Which team should handle this support message?",
 "options": {"billing": "Questions about charges, invoices, refunds and payment methods.",
             "shipping": "Questions about delivery dates, tracking and lost parcels."}}
```

```
// requests.jsonl (or a .csv with columns text,label)
{"text": "I was charged twice for my order", "label": "billing"}
```

## 2. Convert and split once (checklist point 7)

```bash
python skills/optimize-decision-descriptions/scripts/make_dataset.py \
  --options options.json --requests requests.jsonl --key myrouter --out ../myrouter-data \
  --label "Support router" --request "customer's support message" [--train-per-option 5] [--val 300] [--fresh 0]
```

It writes `<out>/<key>/` in the format `decision_opt/data.py` reads, de-duplicates like `decision_opt/rebuild.py`
(drops texts with conflicting labels, keeps the first exact duplicate), splits once with a fixed seed, and prints
warnings and an estimated cost per decision call. Show the user the warnings. The files:

```json
// dataset.json
{"key": "myrouter", "label": "Support router", "n_options": 2, "names": ["billing", "shipping"],
 "instruction": "Which team should handle this support message?",
 "domain": "routes each customer's support message to exactly one of 2 Support router options",
 "request": "customer's support message", "seed_salt": 1234567890,
 "shuffle": "per item i: numpy.random.default_rng(i * 100003 + seed_salt).permutation(n_options)",
 "item_table": {"n": 240, "sha256_texts": "...", "sha256_gold": "..."}}
// splits.json: item ids index the item table; gold maps every listed id to its option index
{"train": [3, 17], "val": [5], "heldout": [0, 1], "fresh": [], "gold": {"0": 1, "1": 0, "3": 0, "5": 1, "17": 1}}
// oneline.json: the start set
{"billing": "Questions about charges, ...", "shipping": "Questions about delivery dates, ..."}
// items.local.json: the request texts, never shipped
{"texts": ["...", "..."], "gold": [1, 0]}
```

`domain` completes the sentence "A decision model ..." in the optimizer prompts; `request` and `label` replace the
Banking77 wording in the ReAPO brief and FAPO tenant docs. Then `export DOPT_DATA=<out>`: every adapter, the scorer
and `decision_opt.evaluate` accept `--ds <key>` for any folder under `DOPT_DATA` with a `dataset.json`.

Training items are what the optimizer reads (texts, gold, the model's choices); validation items reach it only as
accuracy; held-out (and the optional fresh set, frozen now) are scored once at the end. ProTeGi samples 64 training
items per step and GEPA, GEPA-2026, TextGrad and Trace sample 20 (`MB_STEP`), so small option sets need a larger
`--train-per-option`.

## 3. Pick an optimizer

Facts from the paper (pooled held-out gain over the one-line start, five datasets, Jev; details and spend in
`references/paper-results.md`):

- **Optimizers that may rewrite every description gained most:** ReAPO +5.3, FAPO +3.7 points. Both run an agent
  loop in Claude Code and need their upstream clone and environment.
- **Step-wise libraries that edit the instruction plus the 2 options with most minibatch errors per step:**
  TextGrad +1.9, Trace +1.7, GEPA +1.3. Easiest to install (`requirements/libraries.txt`).
- **Instruction-only MIPROv2 gained about 0** (+0.0): it never touches the descriptions.
- Banking77 only: ProTeGi +1.1, SAMMO +0.9, EvoPrompt and GEPA-2026 +0.0.

Default recommendation: ReAPO if the user can set up its clone; otherwise TextGrad or Trace. Do not choose MIPROv2 to
improve descriptions.

Settings live in `decision_opt/core.py` (`STEPS` 30, `K_OPT` 2 options per step, `MB_STEP` 20, `MAXW` 30 words per
description, `INSTR_MAXW` 150) and each adapter's docstring. Point 5: minibatches should usually contain errors at
the starting accuracy. At 95% accuracy a 20-item minibatch has no error with probability 0.95^20, about 0.36; if
validation accuracy of the start is that high, consider raising `MB_STEP`.

## 4. Dry run first (no key, no network, no cost)

```bash
DOPT_DATA=<out> DOPT_TEST_DS=<key> DOPT_DRY=1 python tests/run_dry.py core gepa textgrad trace protegi reapo fapo
```

The dry run uses a random scorer and a stub writer, removes provider keys and writes to a temporary folder. An
adapter whose library this python lacks is SKIPPED with the reason; rerun with the right environment's python
(README, "Dry run"). Fix every FAIL before spending money. Without a dataset of your own, `python tests/run_dry.py`
checks the repo on Banking77.

## 5. Real run under a cap (checklist points 2, 3, 6 and 8)

The scorer already implements points 2, 3, 6 and 8: arg-max prediction, per-item 0/1 score, option order shuffled
per item with a fixed seed, a disk cache, refusals logged; per-item feedback naming the chosen and correct options
with their descriptions and p(correct); text rules checked in code on changed text only (at most 30 words per
description and 150 for the instruction, no 5-word span copied from a training request); and a hard spend cap.

Ask the user, then:

```bash
export OPENROUTER_API_KEY_FILE=<path outside the repo>  # the user creates this file; never print it
export DOPT_DATA=<out> DOPT_RUNS=<out>/runs DOPT_SEARCH_CAP=3.00   # decision-model $ during search (paper: $3)
python adapters/textgrad_adapter.py --ds <key>          # or gepa_, trace_, protegi_, mipro_, gepa2026_adapter.py
python adapters/reapo_adapter.py --ds <key> [--budget 5] # needs REAPO_ROOT; --budget = Claude Code session $
python adapters/fapo_adapter.py run --ds <key> --fresh [--sonnet-cap 8]   # needs FAPO_ROOT
```

ReAPO and FAPO launchers strip provider keys from their child processes, so they need `OPENROUTER_API_KEY_FILE`.
Output: `$DOPT_RUNS/<key>/<optimizer>/result.json` (final instruction and descriptions, `search_usd`, `llm_calls`),
`log.jsonl`, the spend ledger in `$DOPT_RUNS/spend/` and the request cache in `cache/` (`DOPT_CACHE`). Report
decision-model spend and optimizer-LLM calls separately (point 8). Point 4: after the first run, check how many
options it actually changed (step 7 prints it); a step-wise run touches at most 2 options per step.

## 6. Score once on held-out (checklist points 9 and 10)

Ask first; each call has its own cap (`--max-usd`, default 1.0) outside the search cap.

```bash
python -m decision_opt.evaluate heldout --ds <key> --set names     # reference: bare names
python -m decision_opt.evaluate heldout --ds <key> --set oneline   # reference: the start
python -m decision_opt.evaluate heldout --ds <key> --fw textgrad
python -m decision_opt.evaluate fresh   --ds <key> --fw textgrad   # only if the fresh set is not empty
python -m decision_opt.evaluate transfer --ds <key> --fw textgrad --model gemini|pplx13   # other decision models
```

Transfer scoring reads `GEMINI_API_KEY` or `PERPLEXITY_API_KEY` (same rule: the user sets it, never in a file in
the repo).

Score each final set once. Do not go back and tune on held-out results; if the user wants another round, it starts
from the training and validation split again and is reported as a new run.

## 7. Review the accepted edits before using them

```bash
python skills/optimize-decision-descriptions/scripts/compare_sets.py --ds <key> --fw textgrad
```

It prints every changed field before and after with word counts, flags quotes and "e.g." / "for example" / "such
as" (example requests are against the rules), shows names-only, one-line and final held-out accuracy, and a paired
exact McNemar test against the one-line start (refusals dropped from both sides). With the user, read every changed
description: is it true of the option, free of copied requests, and something they would publish as documentation?
Recommend adopting the set only if the paired gain is positive and the texts survive that review. A held-out set of
a few hundred items cannot show a gain of one or two points.

## Make it work with another decision model

Everything goes through `decision_opt/decision_model.py`; the adapters never call a model directly.

1. **Register the model** in the `MODELS` dict: `provider`, `url`, `model_id`, `usd_per_m_in` (USD per 1M input
   tokens, used for the pre-call cap check), `key_env` (name of the env var holding its key) and `label`. If it
   speaks the System One wire format (body `{"model", "state": <request>, "questions": {"intent": {"type": "choice",
   "instructions", "criteria": {"o000": "name: description", ...}}}}`, answer `answers.intent.probabilities` keyed
   `o000`...), that entry with `provider="systemone"` is all it needs, as for `pplx13`.
2. **Otherwise add a provider branch** to the four functions that know wire formats: `build_request()` (URL and
   JSON body from the request, the options in the shown order and the instruction; no secrets in either),
   `headers()` (auth from `api_key(key_env)`), `parse_response()` (a NumPy array of one probability per shown
   option; raise `Refusal` for a refusal) and `cost_usd()` (billed dollars). `DecisionModel.logits()` then returns
   log-probabilities and rejects vectors whose sum is outside 0.5 to 1.5; at most 255 options per request. Keep
   requests going through `call()` so the cache and the spend cap apply, and through `shuffled_logits()` so the
   per-item shuffle is undone. For a non-HTTP model, `DecisionModel(..., transport=fn)` takes
   `fn(url, body, headers) -> response dict`; `core.scorer()` builds the model without one, so pass it there.
3. **Use it for search** by setting `MODEL = "<your key>"` in `decision_opt/core.py` (every adapter's `Run` and
   held-out scoring use it), or only for scoring with `evaluate transfer --model <your key>`.
4. **Test without spending:** `test_core()` in `tests/run_dry.py` drives the client with a fake transport (request
   format, shuffle, cache, refusal, cap); copy that pattern with a recorded response of the new API, then run one
   small real call after the user agrees.
