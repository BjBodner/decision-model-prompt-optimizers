"""One-step pipeline of the {{TENANT}} tenant (documentation stub; evals never import it).

Node `decide` (output_key "decide"): a decision model reads the instruction and every option, shown as
`name: description` in a per-request shuffled order, and returns a probability for each option given the user's
request (`context.request`). The chosen option is the argmax; it is both `step_outputs["decide"]` and `output_text`.

The prompt artifact is `chain.config.prompt_paths["decide"]` (a variant file; see docs/prompt-contract.md). The
decision model, its settings and the option order are fixed and live outside this workspace; the tenant eval
runner (code/run_eval.py) is the only way to run this pipeline.
"""


def build_chain(provider, config):
    raise NotImplementedError("run evals with tenants/{{TENANT}}/code/run_eval.py (see docs/eval-operations.md)")
