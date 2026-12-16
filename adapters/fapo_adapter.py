"""FAPO (Kassianik et al., "FAPO: Fully Automated Prompt Optimization of Multi-Step LLM Pipelines", arXiv:2606.19605)
on one dataset with Jev 1.14: FAPO's Claude Code optimization loop on the description task.

Code: https://github.com/cisco-foundation-ai/fully-automated-prompt-optimization (Apache-2.0), commit
9ee886e52e5ebcd04383bcae198f2f9edbcc5f66. This repository does not include it. Clone it at that commit, create its
environment (`pip install -e .` in a .venv inside the clone) and point FAPO_ROOT at the clone (FAPO_PYTHON at its
python if it is not <FAPO_ROOT>/.venv/Scripts/python.exe or <FAPO_ROOT>/.venv/bin/python). We use FAPO's
coding-agent mode: its `.claude/agents/optimization.md` orchestrator (run with `claude -p --agent optimization`, as
FAPO's own scripts/optimize-loop.sh does), which dispatches its `step-attribution` and `variant-reviewer` subagents.
FAPO's headless optimizer (needs an API key) is not used.

  python adapters/fapo_adapter.py run --ds b77 --fresh        # setup + baseline + rounds + final
  python adapters/fapo_adapter.py setup --ds b77 [--fresh] [--train-n N] [--max-variants 50]
  python adapters/fapo_adapter.py baseline|loop|final|status --ds b77 [--rounds 10] [--hours 8] [--sonnet-cap 8]
  DOPT_DRY=1 python adapters/fapo_adapter.py run --ds b77 --fresh --smoke   # random scorer, 1 round, 50 train items

Mapping of FAPO's interfaces to this study
  tenant          tenants/<ds>_jev/ inside the FAPO clone, generated from adapters/fapo/tenant/ (docs, stubs, eval
                  runner), re-worded per dataset (option count, dataset name). FAPO's required tenant docs pass its
                  scripts/check_tenant_docs.py.
  pipeline        one step, `decide`: the decision model reading the instruction + every `name: description` option
                  (chains/decide.py is a documentation stub; the model lives behind decision_opt.score).
  prompt artifact prompts/modules/decide/variant-NNN.md: `## Instruction` + `## Options` (`- name: description`
                  lines). The only editable artifact; variant-001 = the start set (one-line descriptions, base
                  instruction).
  dataset         datasets/train.jsonl in FAPO's unified schema (case_id, context.request, expected.label), the 500
                  training items. Validation (300) is not on disk; held-out and fresh never reach the workspace.
  scorer/rubric   composite_score = 100 x exact match of the arg-max option with the gold option (mean = accuracy);
                  score_breakdown.p_gold. code/scorer.py documents it; the real scorer is decision_opt.score.
  eval runner     code/run_eval.py (stdlib) replaces `hephaestus.cli eval` / `/eval-runner`: variant -> cand.json ->
                  `python -m decision_opt.score train|val --fw fapo` -> FAPO run bundle (results.jsonl with
                  per-request step_outputs, summary.md with misrouted requests and confused pairs) + attribution.json
                  from FAPO's own src/hephaestus/analysis/step_attribution.py. Every eval goes to evals/ledger.jsonl.
  held-out check  FAPO's validation acceptance = scorer `val` (300 items, accuracy only): accept a variant only if
                  its validation accuracy is strictly higher than the current best's.
  scope contract  docs/iteration-playbook.md: prompt level only, the Scope Constraint glob
                  prompts/modules/decide/variant-*.md, data hygiene, budgets, and the text rules.
  final pick      highest validation accuracy in the ledger (earliest on ties) = FAPO's kept best; its scored
                  cand.json becomes best.json and result.json.

Settings
  optimizer       Claude Code `claude -p --agent optimization --model sonnet --effort high --output-format
                  stream-json --verbose`, FAPO's round prompts and status tag (scripts/optimize-loop.sh). Sonnet for
                  the orchestrator and both subagents: FAPO's three agent prompts are passed verbatim with --agents
                  and model "sonnet" (plus CLAUDE_CODE_SUBAGENT_MODEL=sonnet); a round that used any other model
                  stops the loop.
  permissions     --permission-mode dontAsk + --setting-sources project + a generated --settings file: read inside
                  the FAPO clone, write only tenants/<tenant>/ (minus code/, evals/, datasets/, chains/), shell only
                  for the tenant eval runner, subagents allowed, WebFetch/WebSearch denied.
  budgets         <= 10 rounds (fresh claude sessions; FAPO's optimize-loop default), <= 50 new variants (FAPO paper
                  cap; enforced by the runner), the $3 search cap (the runner stops at budget_exhausted or when the
                  last known budget cannot cover the next eval), wall clock --hours, and an optimizer-LLM cap
                  (--sonnet-cap, default $8 API-equivalent): before each round, the summed cost of the finished
                  rounds is checked, and no new round starts once it reaches the cap (a round in progress is not
                  cut, so a run can end above the cap). The paper's Banking77 run had no such check; it ended after
                  one round.
  screening       train eval on all 500 training items per variant; validation eval only if train accuracy >=
                  the current best's.
  llm_calls       N = distinct assistant API messages in the stream-json logs (main agent + forwarded subagents);
                  Claude Code turns and its notional cost are logged in claude/usage.json.

Deviations from FAPO's defaults
  1. Sonnet for the orchestrator and both subagents (FAPO's frontmatter: optimization opus, variant-reviewer opus,
     step-attribution sonnet).
  2. dontAsk with a narrow allow-list instead of optimize-loop.sh's --dangerously-skip-permissions; no web research
     (the datasets are public and their test requests must not reach the descriptions).
  3. Evals run through our runner (no LangGraph chain, provider or K8s; the round prompts say "local runner").
  4. Acceptance on validation is "strictly higher accuracy than the current best", not the headless optimizer's
     paired bootstrap test. Train screen before a validation eval, as in FAPO's headless screen.
  5. Baseline train + validation evals are run by this script before round 1 (same runner, same cost).
  6. The final pick is made by code from the ledger (same rule as the agent's).

Decision-model key. The launcher removes OPENROUTER_API_KEY (and every other provider key) from the environment of
the Claude Code session; the scorer the eval runner calls then reads the key from the file named by
OPENROUTER_API_KEY_FILE (keep that file outside the repository and outside the FAPO clone).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import _common
from _common import C
from decision_opt import data
from decision_opt import score as S

HERE = Path(__file__).resolve().parent
TPL = HERE / "fapo" / "tenant"
FW = "fapo"
COMMIT = "9ee886e52e5ebcd04383bcae198f2f9edbcc5f66"
SCORER_PY = Path(os.environ.get("DOPT_SCORER_PYTHON", sys.executable)).as_posix()
USD_PER_CALL = 0.00015                                       # ~$0.15 per 1,000 uncached decision-model calls
DROP_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
            "OPENROUTER_API_KEY", "PERPLEXITY_API_KEY")
# set by configure()
RUN = R = FAPO = TENANT = TEN = VPY = PY_REL = OUTD = CL = RUNNER_LINE = None

# Per-dataset wording of the tenant docs (written for Banking77; only these words change).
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
    return re.sub(r"(?<![\w.$])77(?![\w.%])", str(n), t)


def configure(ds):
    global RUN, R, FAPO, TENANT, TEN, VPY, PY_REL, OUTD, CL, RUNNER_LINE
    RUN = R = C.Run(ds, FW)
    root = os.environ.get("FAPO_ROOT")
    if not root:
        if not C.DRY:
            raise SystemExit("set FAPO_ROOT to a clone of cisco-foundation-ai/fully-automated-prompt-optimization "
                             f"at commit {COMMIT}")
        root = str(C.RUNS / "_fapo_dry_root")                     # dry run without a FAPO checkout
    FAPO = Path(root)
    TENANT = f"{ds}_jev"
    TEN = FAPO / "tenants" / TENANT
    win = FAPO / ".venv" / "Scripts" / "python.exe"
    if os.environ.get("FAPO_PYTHON"):
        VPY = Path(os.environ["FAPO_PYTHON"])
    else:
        VPY = win if (win.exists() or os.name == "nt") else FAPO / ".venv" / "bin" / "python"
    try:
        PY_REL = VPY.resolve().relative_to(FAPO.resolve()).as_posix()   # eval command as the agent must type it
    except ValueError:
        PY_REL = VPY.as_posix()
    OUTD = R.G
    CL = OUTD / "claude"
    RUNNER_LINE = (f"Run every eval with the tenant eval runner exactly as documented in tenants/{TENANT}/docs/"
                   "eval-operations.md (local; there is no K8s, no deploy script and no hephaestus.cli eval for this "
                   "tenant). Run evals one at a time, with the Bash tool, as one plain command from the FAPO root: "
                   f"`{PY_REL} tenants/{TENANT}/code/run_eval.py ...` (no cd, no &&, no pipes; anything else is "
                   "denied).")


# FAPO's scripts/optimize-loop.sh prompts (RUNNER_LINE, in configure(), replaces its K8s line by our local runner).
INITIAL = 'Optimize eval quality for tenant "{t}".\n{goal}\n\n{runner}'
CONTINUE = ('Continue optimizing tenant "{t}". Your previous round ended (likely context or turn limit).\n{goal}\n'
            "Read iteration-memory.jsonl to recover state. Pick up where you left off.\n\n{runner}")
STATUS = """IMPORTANT: At the END of your response, you MUST emit exactly one of these XML tags:
- <optimization_status>requirements met</optimization_status> if the optimization goal has been met or all allowed levels are exhausted
- <optimization_status>requirements not met</optimization_status> if there is more work to do

Always emit this tag, even if you encountered an error. This is machine-parsed."""
GOAL = ("Goal: the highest validation accuracy of the decision model, by rewriting its instruction and the {n} option "
        "descriptions (prompt level only; see the playbook's scope contract). The baseline variant-001 has already "
        "been evaluated on train and val (evals/ledger.jsonl). There is no target score: continue until the variant "
        "budget ({mv} new variants) or the search budget is exhausted (the runner then refuses evals and evals/STOP "
        "exists), or the prompt level is exhausted per your strategy ladder. Text rules, also enforced by the "
        "scorer: at most 30 words per description and 150 for the instruction; no example requests or few-shot "
        "examples; never copy 5 or more consecutive words from a training request; option names and count are "
        "fixed.")
SMOKE = (" SMOKE TEST (keep it short): do one cycle only. Use the step-attribution subagent once on the baseline "
         "train run, write exactly one new variant (variant-002), have the variant-reviewer subagent check it once, "
         "evaluate it on train (and on val if it passes the train screen), record the cycle in iteration-memory.jsonl "
         "and change-log.md, then stop and emit the status tag.")


def jdump(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def cand_sha(cand):
    return hashlib.sha256(json.dumps(cand, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def variant_text(cand, head):
    lines = [f"<!-- {head} Format: docs/prompt-contract.md -->", "## Instruction", cand["instruction"], "",
             "## Options"]
    lines += [f"- {n}: {d}" for n, d in cand["descriptions"].items()]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------ setup
def setup(a):
    if TEN.exists():
        if not a.fresh:
            raise SystemExit(f"{TEN} exists; pass --fresh to rebuild it (this deletes its variants and evals)")
        shutil.rmtree(TEN)
    if not VPY.exists():
        raise SystemExit(f"FAPO python missing: {VPY} (set FAPO_PYTHON)")
    seed = S.seed_candidate(R)
    names = list(R.names)
    assert list(seed["descriptions"]) == names and not any(": " in n for n in names)
    cand = {"instruction": " ".join(seed["instruction"].split()),
            "descriptions": {n: " ".join(seed["descriptions"][n].split()) for n in names}}
    n_train, n_val = len(R.train), len(R.val)
    sub = {"TENANT": TENANT, "DATE": dt.date.today().isoformat(), "N_OPTIONS": str(len(names)),
           "N_TRAIN": str(n_train), "N_VAL": str(n_val), "MAX_VARIANTS": str(a.max_variants), "PY": PY_REL,
           "TRAIN_DESC": (f"{a.train_n} of the {n_train} train requests, fixed sample" if a.train_n
                          else f"all {n_train} requests"),
           "USD_TRAIN": f"${(a.train_n or n_train) * USD_PER_CALL:.3f}", "USD_VAL": f"${n_val * USD_PER_CALL:.3f}"}
    for src in TPL.rglob("*"):
        if src.is_dir():
            continue
        dst = TEN / src.relative_to(TPL)
        dst.parent.mkdir(parents=True, exist_ok=True)
        txt = src.read_text(encoding="utf-8")
        for k, v in sub.items():
            txt = txt.replace("{{" + k + "}}", v)
        assert "{{" not in txt, f"unfilled placeholder in {src}"
        dst.write_text(txt, encoding="utf-8")
    vdir = TEN / "prompts" / "modules" / "decide"
    vdir.mkdir(parents=True)
    (vdir / "variant-001.md").write_text(variant_text(cand, "variant-001: baseline (one-line descriptions, "
                                                            "default instruction)."), encoding="utf-8")
    (TEN / "datasets").mkdir()
    with open(TEN / "datasets" / "train.jsonl", "w", encoding="utf-8") as f:
        for i in R.train:
            f.write(json.dumps({"case_id": str(int(i)), "task_type": "intent_choice",
                                "context": {"request": R.texts[i]}, "expected": {"label": names[R.gold[i]]},
                                "metadata": {}}, ensure_ascii=False) + "\n")
    for split in ("train", "val"):
        jdump(TEN / "configs" / f"{split}.json", {
            "tenant_id": TENANT, "split": split, "provider": "study-scorer (decision_opt.score, Jev 1.14)",
            "dataset": {"path": f"tenants/{TENANT}/datasets/train.jsonl" if split == "train" else "held by the scorer"},
            "chain": {"path": f"tenants/{TENANT}/chains/decide.py", "fn": "build_chain",
                      "config": {"prompt_paths": {"decide": f"tenants/{TENANT}/prompts/modules/decide/variant-001.md"},
                                 "optimization_target": "prompt"}},
            "scoring_profile": {"scorer": {"module_path": f"tenants/{TENANT}/code/scorer.py", "class_name": "Scorer"}},
            "output_dir": f"tenants/{TENANT}/evals/{split}"})
    jdump(TEN / "code" / "eval_settings.json", {
        "fw": FW, "ds": R.ds, "scorer_python": SCORER_PY, "repo": C.REPO.as_posix(), "names": names,
        "n_train": n_train, "n_val": n_val,
        "train_n": a.train_n, "train_seed": 0, "max_variants": a.max_variants, "usd_per_call_est": USD_PER_CALL,
        "baseline_sha": cand_sha(cand)})
    for f in TEN.rglob("*"):                                     # per-dataset wording (identity for Banking77)
        if f.is_file() and f.suffix in (".md", ".yaml") and "prompts" not in f.parts and "datasets" not in f.parts:
            t = f.read_text(encoding="utf-8")
            r = render(t, R.ds, len(names))
            if r != t:
                f.write_text(r, encoding="utf-8")
    if not (FAPO / "scripts" / "check_tenant_docs.py").exists() and C.DRY:
        print(f"tenant written: {TEN}\ncheck_tenant_docs: skipped (no FAPO checkout; dry run)")
        return
    p = subprocess.run([str(VPY), "scripts/check_tenant_docs.py", "--tenant", TENANT], cwd=FAPO, capture_output=True,
                       text=True)
    print(f"tenant written: {TEN}\ncheck_tenant_docs: exit {p.returncode} {(p.stdout + p.stderr).strip()[-300:]}")
    if p.returncode:
        raise SystemExit("tenant docs fail FAPO's contract check")


def runner(*args):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", DOPT_RUNS=str(C.RUNS))
    p = subprocess.run([str(VPY), f"tenants/{TENANT}/code/run_eval.py", *args], cwd=FAPO, capture_output=True,
                       text=True, encoding="utf-8", env=env)
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError:
        raise SystemExit(f"runner failed: {p.stdout[-500:]} {p.stderr[-500:]}")


def baseline(a):
    v = f"tenants/{TENANT}/prompts/modules/decide/variant-001.md"
    for split in ("train", "val"):
        r = runner("--variant", v, "--split", split)
        print(f"baseline {split}: {json.dumps({k: r.get(k) for k in ('ok', 'accuracy', 'why', 'search_usd_left')})}")
        if not r.get("ok"):
            raise SystemExit("baseline eval failed")


# ------------------------------------------------------------------------------------------------ claude loop
def settings_file():
    t = f"./tenants/{TENANT}"
    allow = ["Read(./**)", f"Edit({t}/**)", f"Write({t}/**)", "Agent", "Task", "TodoWrite"]
    for py in dict.fromkeys((PY_REL, PY_REL.removesuffix(".exe"))):
        for tool in ("Bash", "PowerShell"):                     # Windows: the optimizer may pick either shell tool
            allow += [f"{tool}({py} tenants/{TENANT}/code/run_eval.py:*)", f"{tool}({py} tenants/{TENANT}/code/run_eval.py *)"]
    deny = ["WebFetch", "WebSearch"] + [f"{tool}({t}/{d}/**)" for tool in ("Edit", "Write")
                                        for d in ("code", "evals", "datasets", "chains")]
    p = CL / "settings.json"
    jdump(p, {"permissions": {"allow": allow, "deny": deny, "defaultMode": "dontAsk"}})
    return p


def agents_file():
    """FAPO's three loop agents, verbatim bodies and descriptions, with model: sonnet. Passed with --agents, which
    takes precedence over the clone's .claude/agents/ (whose frontmatter asks for opus on two of them;
    CLAUDE_CODE_SUBAGENT_MODEL alone did not override that in the smoke test)."""
    out = {}
    for name in ("optimization", "step-attribution", "variant-reviewer"):
        txt = (FAPO / ".claude" / "agents" / f"{name}.md").read_text(encoding="utf-8")
        m = re.match(r"---\n(.*?)\n---\n(.*)", txt, re.S)
        fm, body = m.group(1), m.group(2)
        d = re.search(r"^description:\s*>?\s*\n((?:[ \t]+.*\n?)+)", fm + "\n", re.M)
        desc = " ".join(d.group(1).split()) if d else name
        out[name] = {"description": desc, "prompt": body, "model": "sonnet"}
    p = CL / "agents.json"
    jdump(p, out)
    return p


def status_tag(path):
    tag = ""
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") == "result":
            m = re.search(r"<optimization_status>(.*?)</optimization_status>", str(e.get("result", "")))
            tag = m.group(1).strip() if m else ""
    return tag


def round_models(path):
    ms = set()
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if '"assistant"' in line or '"result"' in line:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("type") == "assistant":
                ms.add((e.get("message") or {}).get("model") or "")
            elif e.get("type") == "result":
                ms |= set(e.get("modelUsage") or {})
    ms.discard("")
    return ms


def kill_tree(p):
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        p.kill()


def one_round_loop(a):
    exe = os.environ.get("CLAUDE_BIN") or shutil.which("claude")
    if not exe:
        raise SystemExit("claude CLI not found")
    CL.mkdir(parents=True, exist_ok=True)
    st, ag = settings_file(), agents_file()
    env = {k: v for k, v in os.environ.items() if k not in DROP_ENV}
    env |= {"DOPT_RUNS": str(C.RUNS), "PYTHONIOENCODING": "utf-8"}
    env["CLAUDE_CODE_SUBAGENT_MODEL"] = "sonnet"
    s = json.loads((TEN / "code" / "eval_settings.json").read_text(encoding="utf-8"))
    goal = GOAL.format(mv=s["max_variants"], n=len(s["names"])) + (SMOKE if a.smoke else "")
    deadline = time.time() + a.hours * 3600
    errors, prog = 0, CL / "progress.log"
    start = len(list(CL.glob("round-*.jsonl")))
    for rnd in range(start + 1, start + a.rounds + 1):
        stt = runner("--status")
        if stt.get("stopped") or stt.get("variants_left", 1) <= 0:
            print(f"stop before round {rnd}: {stt.get('stopped') or 'variant budget used up'}")
            break
        left = deadline - time.time()
        if left < 120:
            print("stop: wall-clock limit")
            break
        prompt = (INITIAL if rnd == 1 else CONTINUE).format(t=TENANT, goal=goal, runner=RUNNER_LINE)
        cmd = [exe, "-p", prompt, "--agents", str(ag), "--agent", "optimization", "--model", "sonnet",
               "--effort", "high",
               "--output-format", "stream-json", "--verbose", "--permission-mode", "dontAsk",
               "--setting-sources", "project", "--settings", str(st), "--append-system-prompt", STATUS]
        if a.max_turns:
            cmd += ["--max-turns", str(a.max_turns)]
        out, err = CL / f"round-{rnd:03d}.jsonl", CL / f"round-{rnd:03d}.stderr"
        t0 = time.time()
        print(f"round {rnd}: claude running (log {out})", flush=True)
        with open(out, "w", encoding="utf-8") as fo, open(err, "w", encoding="utf-8") as fe:
            p = subprocess.Popen(cmd, cwd=FAPO, env=env, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL)
            try:
                code = p.wait(timeout=left)
            except subprocess.TimeoutExpired:
                kill_tree(p)
                code = "timeout"
        tag = status_tag(out)
        line = (f"{dt.datetime.now().isoformat(timespec='seconds')} round={rnd} exit={code} "
                f"secs={time.time() - t0:.0f} status=\"{tag or 'no tag'}\"")
        with open(prog, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)
        other = sorted(m for m in round_models(out) if "sonnet" not in m)
        if other:
            print(f"stop: round {rnd} used non-Sonnet models {other}")
            break
        if code == "timeout":
            break
        if code != 0:
            errors += 1
            if errors >= 3:
                print("abort: 3 consecutive claude errors")
                break
            continue
        errors = 0
        if tag == "requirements met":
            break
    usage()


def usage():
    """Claude Code use over all rounds: distinct API messages (main + subagents), turns, notional cost, models."""
    ids, turns, cost, models, rounds = set(), 0, 0.0, {}, 0
    for f in sorted(CL.glob("round-*.jsonl")):
        rounds += 1
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("type") == "assistant":
                ids.add((e.get("message") or {}).get("id"))
            elif e.get("type") == "result":
                turns += int(e.get("num_turns") or 0)
                cost += float(e.get("total_cost_usd") or 0)
                for m, u in (e.get("modelUsage") or {}).items():
                    models[m] = round(models.get(m, 0) + float(u.get("costUSD") or 0), 4)
    ids.discard(None)
    u = {"rounds": rounds, "api_messages": len(ids), "num_turns": turns, "claude_cost_usd_notional": round(cost, 4),
         "models": models}
    jdump(CL / "usage.json", u)
    return u


# ------------------------------------------------------------------------------------------------ final
def pick():
    L = [json.loads(x) for x in (TEN / "evals" / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    best = None
    for r in L:
        if r.get("ok") and r["split"] == "val" and (best is None or r["accuracy"] > best["accuracy"]):
            best = r
    if best is None:
        raise SystemExit("no successful val eval in the ledger")
    n_var = len({r["sha"] for r in L if r.get("ok") and r["split"] == "train"}) - 1
    return best, L, n_var


def final(a):
    R = RUN
    best, L, n_var = pick()
    cand = json.loads((TEN / best["run_dir"] / "cand.json").read_text(encoding="utf-8"))
    jdump(OUTD / "best.json", cand)
    u = usage()
    shutil.copy2(TEN / "evals" / "ledger.jsonl", OUTD / "ledger.jsonl")
    for f in ("iteration-memory.jsonl", "change-log.md"):
        if (TEN / "docs" / f).exists():
            shutil.copy2(TEN / "docs" / f, OUTD / f)
    shutil.copytree(TEN / "prompts" / "modules" / "decide", OUTD / "variants", dirs_exist_ok=True)
    base_val = next((r["accuracy"] for r in L if r.get("ok") and r["split"] == "val"), None)
    note = (f"FAPO (Claude Code agent mode, commit 9ee886e) on Sonnet; best {best['variant']} val {best['accuracy']:.4f} "
            f"(baseline val {base_val}); {n_var} variants scored, {sum(1 for r in L if r['split'] == 'val')} val evals, "
            f"{u['rounds']} rounds, {u['num_turns']} turns, {u['api_messages']} API messages"
            + (" [DRY RUN]" if C.DRY else ""))
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=str(C.REPO))   # a fresh process: current spend
    p = subprocess.run([SCORER_PY, "-m", "decision_opt.score", "final", "--ds", R.ds, "--fw", FW, "--cand",
                        str(OUTD / "best.json"), "--llm-calls", str(u["api_messages"]), "--note", note],
                       capture_output=True, text=True, encoding="utf-8", cwd=str(C.REPO), env=env)
    print(p.stdout.strip(), p.stderr.strip()[-500:])
    print(json.dumps({"best": best, "usage": u}, indent=1))


def status(a):
    print(json.dumps(runner("--status") | {"usage": usage() if CL.exists() else None}, indent=1))


def sonnet_used():
    """Summed API-equivalent cost of the finished Claude Code rounds."""
    tot = 0.0
    for f in sorted(CL.glob("round-*.jsonl")) if CL.exists() else []:
        best = 0.0
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            if '"result"' in line:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if e.get("type") == "result":
                    best = max(best, float(e.get("total_cost_usd") or 0))
        tot += best
    return tot


def loop(a):
    """FAPO's round loop, one round at a time, with the optimizer-LLM cap checked before each round."""
    for k in range(a.rounds):
        used = sonnet_used()
        if used >= a.sonnet_cap:
            print(f"stop: Sonnet usage ${used:.2f} (API-equivalent) reached the ${a.sonnet_cap:.2f} cap")
            break
        n0 = len(list(CL.glob("round-*.jsonl"))) if CL.exists() else 0
        a1 = argparse.Namespace(**vars(a))
        a1.rounds = 1
        one_round_loop(a1)
        rounds = sorted(CL.glob("round-*.jsonl"))
        if len(rounds) == n0:                                    # the loop stopped before starting a round
            break
        if status_tag(rounds[-1]) == "requirements met":
            print(f"stop: round {len(rounds)} reported requirements met")
            break
    print(f"Sonnet usage ${sonnet_used():.2f} (API-equivalent)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "setup", "baseline", "loop", "final", "status"])
    ap.add_argument("--ds", required=True, choices=data.DATASETS)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--train-n", type=int, default=None, help="train subsample per eval (default: all 500)")
    ap.add_argument("--max-variants", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--sonnet-cap", type=float, default=8.0, help="optimizer-LLM cap, USD API-equivalent")
    ap.add_argument("--smoke", action="store_true", help="1 round, 50 train items, one variant, 60 turns max")
    a = ap.parse_args()
    configure(a.ds)
    if a.smoke:
        a.rounds, a.train_n, a.max_turns = 1, a.train_n or 50, a.max_turns or 60
        a.hours = min(a.hours, 1.0)
    if a.cmd in ("run", "setup"):
        setup(a)
    if a.cmd in ("run", "baseline"):
        baseline(a)
    if a.cmd in ("run", "loop"):
        loop(a)
    if a.cmd in ("run", "final"):
        final(a)
    if a.cmd == "status":
        status(a)


if __name__ == "__main__":
    main()
