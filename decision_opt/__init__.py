"""decision_opt: the shared pieces every optimizer adapter in this repository uses.

  decision_model  decision requests, per-item option shuffle, disk cache, spend ledger and cap, backends
  data            datasets, splits and one-line descriptions from data/<ds>/
  rebuild         rebuilds the request texts from the public datasets (texts are not shipped)
  core            Run (one optimizer on one dataset), the text rules, feedback lines, the scorer
  score           the shared scorer and rule checker for whole candidates (Python API and command line)
  evaluate        held-out, fresh and transfer scoring of a finished run
  writer          the optimizer LLM (Claude Sonnet through headless Claude Code) and the dry-run stub
"""
