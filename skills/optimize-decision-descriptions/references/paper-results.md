# What the paper found (for choosing an optimizer and a budget)

All numbers come from this repository: `paper/reference/paperV2_stats.json` (accuracy and paired tests) and
`data/costs.json` (search spend). Decision model: Jev 1.14. Every optimizer started from the same one-line
descriptions and ran with the shared settings in README.md (30 steps, 2 options per step, minibatches of 20, $3
search cap, 500 training and 300 validation items).

## Held-out accuracy gain over the one-line start, pooled over five datasets (5,035 items)

| Optimizer | What a step may edit | Gain (points) | 95% interval |
|---|---|---|---|
| ReAPO | instruction and every description (agent loop) | +5.3 | 4.5 to 6.2 |
| FAPO | instruction and every description (agent loop) | +3.7 | 3.1 to 4.3 |
| TextGrad | instruction + the 2 options with most minibatch errors | +1.9 | 1.3 to 2.5 |
| Trace (OptoPrime) | instruction + the 2 options with most minibatch errors | +1.7 | 1.1 to 2.4 |
| GEPA | 2 options per proposal, the instruction every 4th | +1.3 | 0.8 to 1.8 |
| MIPROv2 | instruction only (descriptions stay one-line) | +0.0 | -0.2 to 0.2 |

One-line descriptions versus bare option names: +3.5 points (2.6 to 4.4), same pooled held-out items. Writing one
sentence per option is the first and cheapest step.

Second batch, Banking77 only (1,000 held-out items), gain over the one-line start: ProTeGi +1.1 (p = 0.20), SAMMO
+0.9 (p = 0.049), EvoPrompt +0.0, GEPA-2026 +0.0.

## Per-dataset held-out accuracy (%)

| Dataset (options) | names | one-line | MIPROv2 | GEPA | Trace | TextGrad | FAPO | ReAPO |
|---|---|---|---|---|---|---|---|---|
| MTOP (113) | 84.9 | 89.2 | 89.3 | 90.6 | 91.6 | 92.2 | 93.3 | 93.2 |
| Banking77 (77) | 79.9 | 84.7 | 84.7 | 85.2 | 86.0 | 86.0 | 84.7 | 87.3 |
| CLINC150 (150) | 92.9 | 93.6 | 93.6 | 93.9 | 94.8 | 94.7 | 96.4 | 96.4 |
| MASSIVE (60) | 81.0 | 84.9 | 84.9 | 84.9 | 84.3 | 85.0 | 85.4 | 86.6 |
| MetaTool (199) | 54.8 | 58.6 | 58.6 | 62.9 | 63.0 | 62.5 | 69.8 | 74.2 |

The largest gains were on MetaTool, the dataset with the weakest start. Your data may behave differently: always
compare against your own one-line start on your own held-out set.

## Transfer to other decision models

Sets optimized on Jev were scored unchanged on Gemini Decision 1 and pplx-decider-v1.3
(`python -m decision_opt.evaluate transfer`). On Gemini Decision 1, ReAPO kept +4.9, FAPO +3.2 and TextGrad +1.1
points over the one-line start (pooled). On pplx-decider-v1.3 the picture was mixed per dataset (paper, transfer
table). Optimize on, or at least re-score on, the model you deploy.

## Search spend per run (range over the five datasets)

| Optimizer | Decision-model $ (search) | Optimizer-LLM $ (API-equivalent list price) |
|---|---|---|
| ReAPO | 0.18 to 0.71 | 0.52 to 1.30 |
| FAPO | 0.71 to 2.92 | 3.46 to 9.78 |
| TextGrad | 0.95 to 2.75 | 6.87 to 10.46 |
| Trace | 0.77 to 2.00 | 1.63 to 2.81 |
| GEPA | 0.73 to 2.10 | 0.93 to 5.95 |
| MIPROv2 | 0.08 to 0.23 | 3.37 to 5.32 |

The optimizer LLM is Claude Sonnet through your Claude Code login (`decision_opt/writer.py`); the dollar figures
are API-equivalent list prices. Held-out and fresh scoring are outside these numbers (`evaluate --max-usd`, default $1 each).
