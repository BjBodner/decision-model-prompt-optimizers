# Prompt Contract

## Output Format Contract

- The prompt artifact is one file per variant: `prompts/modules/decide/variant-NNN.md`.
- It has exactly two sections, in this order:
  - `## Instruction`, followed by the instruction text (one paragraph, at most 150 words).
  - `## Options`, followed by exactly {{N_OPTIONS}} lines `- <option name>: <description>`, one per option, every
    option name exactly as in variant-001 (same spelling, spaces and case), each description at most 30 words.
- Lines starting with `<!--` and blank lines are ignored. Nothing else may appear in the file.
- There are no `${placeholder}` variables: the decision model receives the request separately and shows the options
  to itself as `name: description`, in a per-request shuffled order, then returns a probability for every option.
  Its answer is the option with the highest probability; there is no free-text output to format.

## Decision Policy

- The decision model must pick the single option whose intent matches the user's banking request.
- Descriptions should state what the option covers and, where it helps, what it does not cover or how it differs
  from the nearest confusable options.
- The instruction applies to every request; use it for rules that cut across options.

## Defang and Safety Rules

- No example requests: do not list, quote or paraphrase user requests, real or invented, and no few-shot examples.
- No copying training requests: no 5 consecutive words from any training request.
- No case-specific hints: every sentence must describe an intent or a general rule, not one request.
- The scorer rejects any variant that breaks the word limits or the copy rule (it then scores nothing).

## Variant Strategy

- Clone the current best variant to the next free number and make one focused change tied to a train failure
  cluster (for example, sharpen the boundary between two confused options in both of their descriptions).
- Conduct failure attribution only on train results.
- Screen on train; accept only on strictly higher val accuracy.

## Non-Goals

- Changing option names, adding or removing options, or reordering them.
- Changing the decision model, its settings, the scorer, or the eval runner.
- Skills, parameters or chain structure (none exist for this tenant).
