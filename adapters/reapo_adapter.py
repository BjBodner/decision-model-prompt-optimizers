"""ReAPO (Dumitrescu et al., "Simplicity is Enough: ReAct Agents for Prompt Optimization", NeurIPS 2026,
arXiv:2611.36061) on one dataset with Jev 1.14, scored only by decision_opt.score.

Code: https://github.com/UiPath/agents-gym-core (MIT), commit 82b3e722583e7f8d1bd64ca1c85a8bd57ae72f03. This
repository does not include it. Clone it at that commit, create its environment (dependencies pinned from its
uv.lock, then `pip install --no-deps -e .`) and point REAPO_ROOT at the clone (REAPO_PYTHON at its python if it is
not <REAPO_ROOT>/.venv/Scripts/python.exe or <REAPO_ROOT>/.venv/bin/python).

What runs. The framework's own loop, unchanged: `gym optimize b77dm --engine claude --optimizer-model sonnet -m jev
-r 5` (ReAPO's released `full` skill, run by the Claude Code CLI through ReAPO's MCP tools; round 0 scores the start
set, rounds 1..5 edit + re-score; every full train run snapshots its prompts; at the end the prompts are set to the
best-on-train round). Our system is a "your own Python agent" gym project, built fresh in --work (REAPO_WORK, default
<runs>/<ds>/reapo_work):
  agents/b77dm/prompts/system_prompt.md          the instruction                 (ReAPO prompt_type "system")
  agents/b77dm/prompts/user_prompt.md            one `name: description` line per option (prompt_type "user")
  agents/b77dm/adapter.py                        run(): batches concurrent datapoints and scores them with
                                                 `python -m decision_opt.score train --fw reapo --ids ...`
  evaluation set                                 the 500 training items: request text, item id, gold option.
                                                 No validation or test text is in the project.
  custom evaluator                               accuracy (chosen == gold) with request, p(gold) and note in details.
The agent and evaluator names ("b77dm", "b77dm_acc") are the ones every run in the paper used, on every dataset.

Tool mapping (ReAPO tool -> what the optimizer sees here):
  run_agent_async / wait_for_run   -> testbed run of the adapter = scorer `train` on the run's items (cached, capped)
  get_full_results                 -> train accuracy + per item PASS/FAIL; failures: request, gold (Expected),
                                      chosen (Actual), p_gold, note (rule violation / parse problem)
  get_agent_messages               -> a synthetic LLM span per item: instruction, request -> chosen option + p(gold)
  get_datapoint                    -> request + gold option (no expectedAgentBehavior exists)
  update_prompt / get_prompt       -> the two prompt files above; save/read_optimizer_log -> round snapshots
Validation accuracy is never shown to the optimizer; this script records it after the run.

Settings. R = 5 rounds (ReAPO default), keep best-on-train (ReAPO's rule), skill `full`, optimizer `sonnet` through
the installed Claude Code CLI, Claude Code session budget -b (USD at list prices, the framework's
`--max-budget-usd`): $5 by default; the paper's Banking77 run used $25 (`--budget 25`). Testbed concurrency 50,
1 run per datapoint (scoring is deterministic and cached). Decision-model spend stays inside the $3 search cap.

Deviations from the method's defaults (and why):
  1. Task brief: adapters/reapo/brief.md is appended to the released `full` skill (run_gym.py patches the skill
     loader; nothing in the clone is edited). It states that the target is a decision model, the text rules, and how
     the tools map onto it. It is re-worded per dataset (option count, dataset name, what a request is).
  2. Target system: a fixed decision model wrapped as a Python adapter, not an LLM agent; traces are synthetic
     decision records. The eval "model" (-m) is a placeholder name the adapter ignores; the testbed's chat model
     points at an unreachable local URL, and provider keys are removed from the gym process environment.
  3. Scoring goes through the shared scorer, so rule-breaking prompts score 0 on every item (with the reason in
     `note`), and scoring stops at the search cap.
  4. Only a train split exists in the gym project; selection uses train only, as in ReAPO.
  5. Final pick = ReAPO's best-on-train round; its validation accuracy is recorded, not used for selection. A gym run
     that exits with an error is never registered.
  6. Windows: (a) wincompat.py, installed into the ReAPO environment as a .pth hook and active only with
     REAPO_WINCOMPAT=1, replaces ':' by '=' in the testbed's loop_key (a directory name) and lets the MCP tools'
     agent-relative paths use backslashes; (b) agent.yaml names the callable loop `fw2loop.g` (same function) to stay
     under the 260-character path limit; (c) if the Claude session ends early, run_gym.py calls the framework's own
     restore_best_round.
  7. The Claude Code session runs with CLAUDE_CODE_DISABLE_CLAUDE_MDS=1 and CLAUDE_CODE_DISABLE_AUTO_MEMORY=1, so
     your own CLAUDE.md files and memory do not enter the optimizer's context.

Decision-model key. The launcher removes OPENROUTER_API_KEY (and every other provider key) from the environment of
the gym process and the Claude Code session it starts. The scorer it calls then reads the key from the file named by
OPENROUTER_API_KEY_FILE (keep that file outside the repository).

  python adapters/reapo_adapter.py --ds b77 [--budget 25]
  DOPT_DRY=1 python adapters/reapo_adapter.py --ds b77 --rounds 1 --n-train 50 --no-final   # random scorer; the
                                                       # loop itself still runs Claude Code (needs a login)
  python adapters/reapo_adapter.py --ds b77 --build-only --work <dir>     # build the gym project, run nothing
Outputs: <runs>/<ds>/reapo/ (log.jsonl, best.json, reapo_summary.json, result.json, workspace copy).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import _common
from _common import C
from decision_opt import score as S

HERE = Path(__file__).resolve().parent
GLUE = HERE / "reapo"
sys.path.insert(0, str(GLUE / "agent"))
import prompt_files  # noqa: E402

FW = "reapo"
AGENT = "b77dm"                                           # the gym agent name of every run in the paper
COMMIT = "82b3e722583e7f8d1bd64ca1c85a8bd57ae72f03"
EVAL_MODEL = "jev"                                        # placeholder; the adapter never calls a model
EVALUATOR = "b77dm_acc"
# Provider credentials and tracing exports the gym process must not see.
DROP_ENV = ("OPENAI_API_KEY", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "ANTHROPIC_API_KEY", "CLAUDE_API_KEY",
            "GEMINI_API_KEY", "GOOGLE_API_KEY", "FIREWORKS_API_KEY", "OPENROUTER_API_KEY", "PERPLEXITY_API_KEY",
            "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY", "LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING")

# Per-dataset wording of the brief and agent.yaml (written for Banking77; only these words change).
LABEL = {"b77": "Banking77", "mtop": "MTOP", "clinc": "CLINC150", "massive": "MASSIVE", "metatool": "MetaTool"}
REQUEST = {"b77": "customer's banking request", "mtop": "user's request to a voice assistant",
           "clinc": "user's request to a virtual assistant", "massive": "user's request to a voice assistant",
           "metatool": "user's request that one tool should handle"}


def wording(ds):
    """(dataset label, what a request is): the paper's wording, or dataset.json's `label` and optional `request` for a
    dataset of your own."""
    if ds in LABEL:
        return LABEL[ds], REQUEST[ds]
    card = C.jread(C.data.DATA / ds / "dataset.json")
    return card["label"], card.get("request", "user's request")


def render(text, ds, n):
    """Banking77 wording -> the target dataset. Identity for ds == 'b77'."""
    if ds == "b77":
        return text
    label, request = wording(ds)
    t = text.replace("A customer's banking request.", f"A {request}.")
    t = t.replace("customer's banking request", request).replace("banking request", "request")
    t = t.replace("customer request", "user request").replace("customer text", "request text")
    t = t.replace("Banking77 customer-service intents", f"{label} options")
    t = t.replace("Banking77 intents", f"{label} options")
    t = t.replace("Banking77", label)
    return re.sub(r"(?<![\w.$])77(?![\w.%])", str(n), t)        # whole number only (not the id b77dm)


def log(msg):
    print(f"[reapo {dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def reapo_root():
    r = os.environ.get("REAPO_ROOT")
    if not r:
        raise SystemExit("set REAPO_ROOT to a clone of UiPath/agents-gym-core at commit " + COMMIT)
    return Path(r)


def reapo_python():
    if os.environ.get("REAPO_PYTHON"):
        return Path(os.environ["REAPO_PYTHON"])
    root = reapo_root()
    for p in (root / ".venv" / "Scripts" / "python.exe", root / ".venv" / "bin" / "python"):
        if p.exists():
            return p
    raise SystemExit(f"no python in {root / '.venv'}; set REAPO_PYTHON")


# ------------------------------------------------------------------------------------------------ gym project
def build(R, work: Path, n_train: int):
    """Fresh gym project: agent files from the template, start prompts, training eval set, re-worded brief."""
    if work.exists():
        shutil.rmtree(work)
    agent = work / "agents" / AGENT
    shutil.copytree(GLUE / "agent", agent, ignore=shutil.ignore_patterns("__pycache__"))
    (work / "gym-project.json").write_text(json.dumps({"version": 1, "agent": AGENT}, indent=2) + "\n")
    shutil.copy2(GLUE / "fw2loop.py", work / "fw2loop.py")
    (work / ".gitignore").write_text("experiments/\ntmp_*/\ncandidates/\n__pycache__/\n")
    names = list(R.names)
    (agent / "options.json").write_text(json.dumps(names, ensure_ascii=False, indent=1), encoding="utf-8")
    seed = S.seed_candidate(R)
    sp, up = prompt_files.render(seed["instruction"], seed["descriptions"], names)
    (agent / "prompts").mkdir(exist_ok=True)
    (agent / "prompts" / "system_prompt.md").write_text(sp, encoding="utf-8")
    (agent / "prompts" / "user_prompt.md").write_text(up, encoding="utf-8")
    items = list(R.train)
    if n_train:                                             # the same draw as `score train --n N --seed 0`
        items = [int(i) for i in np.random.default_rng(0).choice(items, min(n_train, len(items)), replace=False)]
    evals = [{"id": f"tr-{int(i):05d}", "name": f"tr-{int(i):05d}",
              "inputs": {"request": R.texts[i], "item_id": int(i)},
              "evaluationCriterias": {EVALUATOR: {"expectedOutput": {"intent": R.names[R.gold[i]]}}}}
             for i in items]
    es = agent / "evaluations" / "eval-sets"
    es.mkdir(parents=True, exist_ok=True)
    (es / f"evaluation-set-{AGENT}_train.json").write_text(json.dumps(
        {"version": "1.0", "id": f"{AGENT}_train", "name": f"{AGENT}_train", "evaluatorRefs": [EVALUATOR],
         "evaluations": evals}, ensure_ascii=False, indent=1), encoding="utf-8")
    f = agent / "agent.yaml"
    f.write_text(render(f.read_text(encoding="utf-8"), R.ds, len(names)), encoding="utf-8")
    (work / "brief.md").write_text(render((GLUE / "brief.md").read_text(encoding="utf-8"), R.ds, len(names)),
                                   encoding="utf-8")
    log(f"built gym project in {work}: {len(evals)} training datapoints, {len(names)} options ({wording(R.ds)[0]})")
    return items


def install_wincompat():
    """Copy the Windows path fix into the ReAPO environment (idempotent); active only with REAPO_WINCOMPAT=1."""
    sp = Path(subprocess.run([str(reapo_python()), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                             capture_output=True, text=True, check=True).stdout.strip())
    src = (GLUE / "wincompat.py").read_text(encoding="utf-8")
    dst = sp / "dopt_reapo_wincompat.py"
    if not dst.exists() or dst.read_text(encoding="utf-8") != src:
        dst.write_text(src, encoding="utf-8")
    (sp / "dopt_reapo_wincompat.pth").write_text("import dopt_reapo_wincompat\n", encoding="utf-8")


def gym_env(work: Path, ds: str):
    env = {k: v for k, v in os.environ.items() if k not in DROP_ENV}
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", REAPO_WINCOMPAT="1", AGENTS_GYM_LLM_BACKEND="langchain",
               AGENTS_GYM_MODEL_BASE_URL="http://127.0.0.1:9/v1", AGENTS_GYM_MODEL_API_KEY="unused",
               DOPT_SCORER_PYTHON=os.environ.get("DOPT_SCORER_PYTHON", sys.executable), DOPT_REPO=str(C.REPO),
               DOPT_DS=ds, DOPT_RUNS=str(C.RUNS), REAPO_WORK_DIR=str(work), PYTHONPATH=str(work),   # fw2loop.py
               # the optimizer session sees only the skill + brief, not your own CLAUDE.md files or memory
               CLAUDE_CODE_DISABLE_CLAUDE_MDS="1", CLAUDE_CODE_DISABLE_AUTO_MEMORY="1")
    return env


def optimize(work: Path, a, ds):
    cmd = [str(reapo_python()), str(GLUE / "run_gym.py"), str(work), str(work / "brief.md"),
           AGENT, "--engine", "claude", "--optimizer-model", a.model, "-m", EVAL_MODEL,
           "-r", str(a.rounds), "-b", str(a.budget), "-c" if a.resume else "-o"]
    log("gym optimize: " + " ".join(cmd[4:]))
    t0 = time.time()
    with open(work / "gym_optimize.log", "a", encoding="utf-8") as fh:
        p = subprocess.Popen(cmd, cwd=str(work), env=gym_env(work, ds), stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        try:
            for line in p.stdout:
                sys.stdout.write(line)
                fh.write(line)
            p.wait(timeout=max(1.0, a.max_hours * 3600 - (time.time() - t0)))
        except subprocess.TimeoutExpired:
            p.kill()
            log("wall-clock limit reached; the run was stopped")
    log(f"gym optimize exit {p.returncode} after {(time.time() - t0) / 60:.1f} min")
    return p.returncode, time.time() - t0


# ------------------------------------------------------------------------------------------------ after the run
def workspace(work: Path):
    ws = sorted(work.glob(f"tmp_*_{AGENT}_*"))
    return ws[-1] if ws else None


def fw2(ds, cmd, *args):
    """One `python -m decision_opt.score` call in a fresh process (so the search spend it reports is current)."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=str(C.REPO))
    p = subprocess.run([os.environ.get("DOPT_SCORER_PYTHON", sys.executable), "-m", "decision_opt.score", cmd,
                        "--ds", ds, "--fw", FW, *args], capture_output=True, text=True, encoding="utf-8",
                       cwd=str(C.REPO), env=env)
    lines = [ln for ln in p.stdout.splitlines() if ln.strip().startswith("{")]
    if p.returncode or not lines:
        raise SystemExit(f"scorer {cmd} failed: {(p.stderr or p.stdout)[-1500:]}")
    return json.loads(lines[-1])


def finish(R, work: Path, a, exit_code, secs):
    if exit_code not in (0, None) and not a.no_final:
        raise SystemExit(f"gym optimize exited {exit_code}: not registering; see {work / 'gym_optimize.log'}")
    G = R.G
    ws = workspace(work)
    agent = work / "agents" / AGENT
    best = json.loads((ws / "best_round.json").read_text()) if ws and (ws / "best_round.json").exists() else None
    # gym optimize has already set the prompt files to the best-on-train round (restore_best_round).
    cand, problem = prompt_files.parse((agent / "prompts" / "system_prompt.md").read_text(encoding="utf-8"),
                                       (agent / "prompts" / "user_prompt.md").read_text(encoding="utf-8"),
                                       list(R.names))
    if problem:
        raise SystemExit(f"final prompt files do not parse: {problem}")
    C.jwrite(G / "best.json", cand)
    rounds = {}
    for f in sorted(ws.glob("round_*/round_stats.json")) if ws else []:
        s = json.loads(f.read_text())
        rounds[f.parent.name] = {"train": s.get("score"), "datapoints": s.get("datapoints"),
                                 "runs": len(s.get("runs", []))}
    meta = json.loads((ws / "run_metadata.json").read_text()) if ws and (ws / "run_metadata.json").exists() else {}
    opt = meta.get("optimizer_cost") or {}
    check = fw2(R.ds, "check", "--cand", str(G / "best.json"))
    val = fw2(R.ds, "val", "--cand", str(G / "best.json")) if check.get("ok") else {"ok": False, "why": check.get("why")}
    summary = dict(
        framework=FW, method="ReAPO (Dumitrescu et al., NeurIPS 2026, arXiv:2611.36061)",
        code=f"UiPath/agents-gym-core @ {COMMIT}", engine="claude", optimizer_model=a.model, rounds=a.rounds,
        n_train=a.n_train or len(R.train), skill="full + adapters/reapo/brief.md", claude_budget_usd=a.budget,
        dry=C.DRY, gym_exit=exit_code, wall_clock_min=round(secs / 60, 1), best_round=best, train_by_round=rounds,
        missing_options=prompt_files.missing(cand, list(R.names)), val_accuracy=val.get("accuracy"), val=val,
        check=check, claude_turns=opt.get("num_llm_calls"), claude_cost_usd_list_price=opt.get("total_cost_usd"),
        search=fw2(R.ds, "budget"))
    C.jwrite(G / "reapo_summary.json", summary)
    if ws:                                                   # small, auditable copy (experiments/ stay in --work)
        dst = G / "reapo_workspace"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(ws, dst, ignore=shutil.ignore_patterns("*.sqlite3*"))
    log(f"best round {best and best.get('round')} (train {best and best.get('score')}); val {val.get('accuracy')}; "
        f"Claude Code turns {opt.get('num_llm_calls')}; search ${summary['search']['search_usd_used']}")
    if a.no_final:
        log("--no-final: result.json not written")
        return summary
    if not check.get("ok"):
        raise SystemExit(f"final candidate breaks a rule: {check.get('why')}")
    note = (f"ReAPO claude engine (sonnet), R={a.rounds}, best-on-train {best and best.get('round')} "
            f"(train {best and best.get('score')}), val {val.get('accuracy')}, n_train {summary['n_train']}, "
            f"agents-gym-core {COMMIT[:12]}")
    out = fw2(R.ds, "final", "--cand", str(G / "best.json"), "--llm-calls", str(int(opt.get("num_llm_calls") or 0)),
              "--note", note)
    log(f"registered: {out}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ds", required=True, choices=C.data.DATASETS)
    ap.add_argument("--rounds", type=int, default=5, help="ReAPO rounds after the round-0 baseline (default 5)")
    ap.add_argument("--n-train", type=int, default=0, help="training subsample for smoke tests (0 = all 500)")
    ap.add_argument("--budget", type=float, default=5.0, help="Claude Code session budget, USD at list price")
    ap.add_argument("--model", default="sonnet", help="Claude Code optimizer model")
    ap.add_argument("--work", default=os.environ.get("REAPO_WORK"), help="gym project folder")
    ap.add_argument("--max-hours", type=float, default=6.0, help="wall-clock limit for gym optimize")
    ap.add_argument("--resume", action="store_true", help="continue the run in --work (gym optimize -c)")
    ap.add_argument("--finish-only", action="store_true", help="skip the optimizer; val + final from --work")
    ap.add_argument("--build-only", action="store_true", help="build the gym project and stop")
    ap.add_argument("--no-final", action="store_true", help="do not write result.json (smoke tests)")
    a = ap.parse_args()
    R = C.Run(a.ds, FW)
    work = Path(a.work) if a.work else C.RUNS / a.ds / "reapo_work"
    log(f"DOPT_DRY={os.environ.get('DOPT_DRY', '0')}; search used ${S.budget(R)['search_usd_used']} of "
        f"${C.SEARCH_CAP}")
    code, secs = 0, 0.0
    if a.build_only:
        build(R, work, a.n_train)
        return
    if not a.finish_only:
        if not a.resume:
            build(R, work, a.n_train)
        if os.name == "nt":
            install_wincompat()
        code, secs = optimize(work, a, a.ds)
    finish(R, work, a, code, secs)


if __name__ == "__main__":
    main()
