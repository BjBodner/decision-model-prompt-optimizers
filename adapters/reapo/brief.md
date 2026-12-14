## Task brief for this run (read before Round 0)

The agent you optimize is **not an LLM agent that reasons**. It is a fixed decision model for Banking77: for each
customer request it reads ONE instruction and 77 options, each shown as `name: description`, and returns a
probability for every option; its top option is its answer. The eval score is accuracy on the training split
(chosen option == gold option). The only text you can change is what the decision model reads:

- **system prompt** = the instruction (one short paragraph, at most 150 words).
- **user prompt** = the 77 options, exactly one line per option, `name: description`. Keep every option name exactly
  as it is (the part before the first colon); change only the description after it. `update_prompt` replaces the
  whole file, so always send all 77 lines. An option left out is scored with its starting description.

Rules (the scorer enforces them; a prompt that breaks any rule is rejected and every datapoint scores 0):
- At most 30 words per description and at most 150 words for the instruction.
- Say what an option covers and, where useful, what it does not cover (point to the neighbouring option instead).
- No example requests, quoted requests or lists of sample phrasings, in descriptions or in the instruction.
- Never copy or closely paraphrase a training request: any 5 consecutive words shared with a training request
  cause a rejection. Describe the intent in your own general words.
- Plain text, no markdown, no extra lines (no headers, bullets or blank-line separators carrying text).

How the protocol's tools map onto this decision model:
- `get_full_results`: per-datapoint pass/fail; for each failure, `request` (the customer text), `Expected` (gold
  option), `Actual` (chosen option), `p_gold` (probability given to the gold option; low = far off) and `note`
  (rule or parse problems: read it first if the score collapses).
- `get_agent_messages`: the decision record for one datapoint: the instruction, the request and the chosen option
  with p(gold). There is no chain of reasoning to read; the "reasoning error" is which option description pulled
  the request away from the gold one. Its closing line "no terminate span found" is normal for this agent; ignore it.
  For most failures get_full_results already holds everything; open single records only when you need them.
- `get_datapoint`: the request and its gold option. There is no `expectedAgentBehavior` or gold solution; treat the
  gold option name plus its description as the "gold solution".
- Failure taxonomy here means confusion patterns: which gold -> chosen pairs recur, and which wording in the two
  descriptions makes them overlap. Fix them contrastively (sharpen both descriptions of a confused pair; state the
  boundary), and keep descriptions that already work.
- Use full runs (no max_datapoints / datapoints) for every round score, as the protocol says; the best full-run
  train score is kept as the final prompt set. Partial runs are also scored and count against the scoring budget,
  so use them sparingly.
- If a run reports "search budget exhausted", stop evaluating, write final_summary.md and finish.
