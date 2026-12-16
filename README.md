# Prompt Optimization for Decision Models: code and data

This repository holds the code and data for the paper **"Prompt Optimization for Decision Models"** by Benjamin Jacob Bodner.

The paper connects ten open prompt optimizers to a decision model: a model that reads a request and a list of named
options, each with a one-line description, and returns a probability for every option. The optimizers rewrite the
instruction and the option descriptions. The decision model is Jev 1.14 on OpenRouter. There are five datasets
(MTOP, Banking77, CLINC150, MASSIVE, MetaTool), and every optimizer starts from the same one-line descriptions.

To optimize the descriptions of your own router, tool selector or intent classifier, use the Claude Code skill in
`skills/optimize-decision-descriptions/` (see [Use it as a Claude Code skill](#use-it-as-a-claude-code-skill)).

The repository contains:

- `decision_opt/`: the shared scorer. It builds the decision requests, shuffles the option order per item, caches
  identical requests on disk, logs refusals and enforces the search spend cap. It also holds the rule checker, the
  per-item feedback text, the held-out, fresh and transfer evaluation, and the tool that rebuilds the request texts.
- `adapters/`: one adapter per optimizer, with the settings of the paper's runs.
- `tests/`: a dry run of every adapter. It uses a random scorer and a stub writer, so it needs no API key, no
  network and no Claude Code.
- `data/`: for each dataset, the splits (as item ids), the one-line descriptions and instruction, each optimizer's
  final set, and every per-item score file (held-out, fresh, transfer).
- `paper/`: the scripts for the paper's tables and figures, and a check that they reproduce the paper's numbers.
- `skills/optimize-decision-descriptions/`: a Claude Code skill that runs these adapters on your own options and
  labelled requests, with a converter to this repository's dataset format and a review script.

## The ten optimizers

| Optimizer | Adapter | Library or code it runs |
|---|---|---|
| GEPA | `adapters/gepa_adapter.py` | `gepa==0.1.4` |
| TextGrad | `adapters/textgrad_adapter.py` | `textgrad==0.1.8` |
| Trace (OptoPrime) | `adapters/trace_adapter.py` | `trace-opt==0.1.3.8` |
| MIPROv2 | `adapters/mipro_adapter.py` | `dspy==3.5.0` |
| ProTeGi | `adapters/protegi_adapter.py`, `adapters/protegi_finalize.py` | re-implemented here (no library) |
| GEPA, 2026 configuration | `adapters/gepa2026_adapter.py`, `adapters/gepa2026_finalize.py` | `gepa==0.1.4` |
| EvoPrompt | `adapters/evoprompt_adapter.py` | promptolution v2.3.0 (github.com/automl/promptolution @ `cd22002233d2829da1a1aadb425a4d8305f3dc65`) |
| SAMMO | `adapters/sammo_adapter.py` | `sammo==0.3.3` |
| ReAPO | `adapters/reapo_adapter.py`, `adapters/reapo/` | github.com/UiPath/agents-gym-core @ `82b3e722583e7f8d1bd64ca1c85a8bd57ae72f03` (not included) |
| FAPO | `adapters/fapo_adapter.py`, `adapters/fapo/tenant/` | github.com/cisco-foundation-ai/fully-automated-prompt-optimization @ `9ee886e52e5ebcd04383bcae198f2f9edbcc5f66` (not included) |

The ProTeGi adapter re-implements the method, because the original code (microsoft/LMOps) is archived. For ReAPO and
FAPO this repository contains only our adapter and the files it generates: the gym project for ReAPO and the tenant
for FAPO. Clone the upstream code at the commit above and point `REAPO_ROOT` or `FAPO_ROOT` at the clone. Each
adapter's docstring lists its settings and every change from the method's defaults.

The paper's settings, shared by every optimizer:

- 30 steps, 2 options edited per step and minibatches of 20, wherever the method has these settings;
- a $3 cap on decision-model spend during search;
- run seed 20261225;
- at most 30 words per description and 150 words for the instruction;
- no 5-word span copied from a training request;
- 500 training items (5 per option) and 300 validation items.

## Install

Python 3.12. The pins are the versions used in the paper's runs. The libraries need separate environments, because
SAMMO needs numpy 1.x and ReAPO brings its own dependency set.

```
python -m venv .venv && .venv/bin/pip install -r requirements/libraries.txt       # scorer, paper scripts, GEPA, TextGrad, Trace, MIPROv2, ProTeGi, GEPA-2026
python -m venv .venv-evo && .venv-evo/bin/pip install -r requirements/evoprompt.txt
python -m venv .venv-sammo && .venv-sammo/bin/pip install -r requirements/sammo.txt
```

`requirements/core.txt` is enough for the scorer, the data tools and the paper scripts. ReAPO and FAPO run in the
environments of their own clones (`requirements/reapo.txt` lists the ReAPO pins; FAPO is `pip install -e .` inside
its clone). Rendering Figure 2 from its SVG also needs Playwright (optional).

The optimizer LLM is Claude Sonnet, called through the Claude Code CLI (`claude -p`). Install the CLI and log in
before a real run. Set `CLAUDE_BIN` if `claude` is not on the PATH.

## The ten-point checklist (from the paper)

1. Expose the instruction and every option description as separate fields; keep the names fixed.
2. Wrap the decision model as the metric: arg-max prediction, per-item 0/1 score, option order shuffled per item with a fixed seed, a disk cache, and refusals logged.
3. Write per-item feedback that names the chosen and the correct option with their descriptions and the probability of the correct one; route it to the fields the item involves.
4. Decide which fields a step may edit, and check after a trial run how many options the run actually changed.
5. Size minibatches so that most contain errors at the starting accuracy.
6. Enforce the text rules in code on changed text only, and decide whether a violation scores zero, reverts the field, or gets one repair.
7. Split once, before any run: training items the optimizer reads, validation items it sees only as accuracy, and held-out and fresh test sets it never sees.
8. Cap decision-model spend per run inside the scorer and report optimizer-LLM spend separately.
9. Start every optimizer from the same descriptions, and keep a names-only and a start-only score as references.
10. Score the final sets once on held-out items, and re-test them on a fresh set frozen before scoring.

Where each point lives in this repository:

- Points 2, 3, 6 and 8 are in `decision_opt/` (`decision_model.py`, `core.py`, `score.py`).
- Points 1, 4 and 9 are in each adapter.
- Points 7 and 10 are in `data/<ds>/splits.json` and `decision_opt/evaluate.py`.

## Dry run (no API key, no network)

```
DOPT_DRY=1 python tests/run_dry.py                 # every adapter whose library this python can import
python -m pytest tests                             # the same checks through pytest
```

The dry run replaces the decision model with a deterministic random scorer and the optimizer LLM with a stub writer.
It removes every provider key from the environment and writes to a temporary run folder.

An adapter whose library is missing is skipped, and the skip gives the reason. To test those adapters, run the
script again with the right environment's python. EvoPrompt and SAMMO call the scorer in a subprocess, so set
`DOPT_SCORER_PYTHON` to a python that has `requirements/core.txt`:

```
DOPT_SCORER_PYTHON=.venv/bin/python .venv-evo/bin/python tests/run_dry.py evoprompt
DOPT_SCORER_PYTHON=.venv/bin/python .venv-sammo/bin/python tests/run_dry.py sammo
```

ReAPO's and FAPO's optimization loops are driven by the Claude Code CLI, which a dry run cannot replace. Their dry
tests check the glue only:

- ReAPO: the test builds the gym project and, when the ReAPO environment is available, scores datapoints through
  the gym-side adapter.
- FAPO: the test builds the tenant in a stand-in folder, scores the baseline, plays one scripted round and registers
  the final pick.

## Real run

1. **Rebuild the request texts.** The repository does not ship them (see Data). Download the public files at the
   revisions below, then run:
   ```
   python -m decision_opt.rebuild --ds b77
   ```
   This writes `data/b77/items.local.json` and stops if the texts do not match the hashes recorded in the study.
   Repeat for each dataset. MetaTool needs `--src <folder with all_clean_data.csv>`, and MASSIVE's cross-lingual
   texts need `--locales`.
2. **Set the decision-model key.** Set `OPENROUTER_API_KEY`, or `OPENROUTER_API_KEY_FILE` with the path to a file
   holding the key. The ReAPO and FAPO launchers remove provider keys from the environment of the processes they
   start, so for those two use the file. The key is read when a call is made and is never written to disk. Transfer
   scoring also uses `GEMINI_API_KEY` or `PERPLEXITY_API_KEY`.
3. **Run an optimizer:**
   ```
   python adapters/gepa_adapter.py --ds b77
   ```
   The run writes `runs/<ds>/<optimizer>/` (log, `result.json`), with the spend ledger in `runs/spend/` and the
   request cache in `cache/`. Set `DOPT_RUNS` and `DOPT_CACHE` to put them elsewhere. `DOPT_SEARCH_CAP` changes the
   $3 cap.
4. **Score the final set:**
   ```
   python -m decision_opt.evaluate heldout --ds b77 --fw gepa
   python -m decision_opt.evaluate fresh --ds b77 --fw gepa
   python -m decision_opt.evaluate transfer --ds b77 --fw gepa --model gemini
   ```

The decision model is pinned to `typesafe/jev-1.14` on OpenRouter with provider fallbacks disabled. The scorer
rejects any response served by another model. Option texts are sent as `name: description` under neutral keys
(`o000`, `o001`, ...).

## Use it as a Claude Code skill

`skills/optimize-decision-descriptions/` is a [Claude Code](https://claude.com/claude-code) skill. It walks through the
ten-point checklist on your own data: it converts your options and labelled requests into the format of `data/<ds>/`
(`scripts/make_dataset.py`), splits them once, runs the dry run, then a real run under a spend cap, scores the
held-out set and reviews every accepted edit (`scripts/compare_sets.py`). It asks before any paid call and never
writes keys to files.

Install it for all your projects, or for one project, by copying or linking the folder:

```
# macOS / Linux
mkdir -p ~/.claude/skills && ln -s "$PWD/skills/optimize-decision-descriptions" ~/.claude/skills/
# Windows (cmd), a junction instead of a link
mklink /J "%USERPROFILE%\.claude\skills\optimize-decision-descriptions" "%CD%\skills\optimize-decision-descriptions"
# one project only: copy it into that project's .claude/skills/
cp -r skills/optimize-decision-descriptions <project>/.claude/skills/
```

Then ask Claude Code, for example, "optimize my tool selector's option descriptions with ReAPO". Your own datasets
need no code change: any folder under `data/` (or under `DOPT_DATA`) that holds a `dataset.json` is accepted as
`--ds <folder name>` by every adapter, the scorer and `decision_opt.evaluate`.

## Reproducing the paper's numbers

```
cd paper
python stats.py && python rule_counts.py && python fig1.py && python figs.py && python extra_stats.py
python check_reproduce.py
```

These scripts read only `data/` and make no API calls. `check_reproduce.py` compares the outputs with
`paper/reference/` in two parts:

- the statistics, rule counts, edit counts and Figure 1 values that the paper's tables and figures were built from,
  which must agree exactly;
- the other printed numbers in the paper (Brier scores, per-dataset transfer, MetaTool top-k, cross-lingual, Figure 2
  panel D, budget ranges), which must agree to the printed precision.

It lists any number that differs. `python fig2.py` renders Figure 2 from `paper/fig2_setup.svg` if Playwright is
installed.

## Data

Per dataset (`data/<ds>/`, where `<ds>` is `mtop`, `b77`, `clinc`, `massive` or `metatool`):

| File | Contents |
|---|---|
| `dataset.json` | option names, instruction, task wording, shuffle seed and formula, hashes of the item table |
| `splits.json` | item ids of the training (500), validation (300), held-out (1,000; MTOP 1,035) and fresh (1,000) sets, and the gold option of each listed item |
| `oneline.json` | the one-line descriptions every optimizer starts from |
| `runs/<optimizer>/result.json` | the final instruction and descriptions, with run metadata |
| `runs/<optimizer>/heldout.npz`, `fresh.npz` | per-item logits of the final set (`idx`, `z`, `refused`, `sha256`, `model`) |
| `runs/{gepa,textgrad,trace}/rule_events.jsonl` | rule-related events of the run log (event type and reason class only) |
| `scores/{names,oneline}/` | the names-only and one-line reference scores |
| `scores/transfer/{gemini,pplx13}/` | sets optimized on Jev, scored unchanged on Gemini Decision 1 and pplx-decider-v1.3 |
| `scores/crosslingual/{sw-KE,am-ET}/` (MASSIVE) | English-optimized sets scored on Swahili and Amharic inputs |

`data/costs.json` holds the search spend of each run: decision-model dollars and calls, and optimizer-LLM dollars
and messages.

**Request texts are not included.** The rebuild tool recreates them from the public releases. The item ids and gold
labels in `data/` come from the datasets below and remain under their licences; the MTOP-derived files in
`data/mtop/` are shared under CC BY-SA 4.0, as MTOP is. The sources:

| Dataset | Source and revision | Licence |
|---|---|---|
| MTOP (English) | Hugging Face `tasksource/mtop` @ `9fa95557ba2809ad05943880eee5231b4f2463fb` | CC BY-SA 4.0 |
| Banking77 | Hugging Face `PolyAI/banking77` @ `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6` | CC BY 4.0 |
| CLINC150 (in-scope) | Hugging Face `clinc/clinc_oos`, config `plus`, @ `155b9c710419136e17307b80d0a13e68cd46b4ec` | CC BY 3.0 |
| MASSIVE (en-US; sw-KE, am-ET) | Hugging Face `SetFit/amazon_massive_intent_en-US` @ `f7672a018e8ceb37fc0184dcfbb7e665155ffea6`; `..._sw-KE` @ `04cfa3a5cda0234b5bc4ce7e2392e3bb7c3d8f53`; `..._am-ET` @ `97c4f5c472be220f90c7d889c2a19d982f09c507` | CC BY 4.0 |
| MetaTool | github.com/HowieHwong/MetaTool, `dataset/data/all_clean_data.csv` (no revision pinned; the rebuild checks the stored hashes) | MIT |

LEDGAR, which the paper reports in an appendix as an excluded dataset, is not included.

## Licence

The code in this repository is under the MIT licence (`LICENSE`). Third-party code (promptolution, SAMMO,
agents-gym-core, FAPO) is not included and keeps its own licence; see `NOTICE` for the FAPO tenant files. The data
files keep the licences of the datasets they come from (see Data).

## Citation

```
@misc{bodner2026promptoptdm,
  title  = {Prompt Optimization for Decision Models},
  author = {Bodner, Benjamin Jacob},
  year   = {2026},
  url    = {https://github.com/BjBodner/decision-model-prompt-optimizers}
}
```
