"""Dry-run test of every adapter: random scorer, stub writer, no API key, no network, no Claude Code.

  python tests/run_dry.py                    # every adapter, with this python
  python tests/run_dry.py gepa textgrad      # some of them
  python -m pytest tests                     # the same checks through pytest (tests/test_dry.py)

Each adapter is run in a subprocess with DOPT_DRY=1, a temporary DOPT_RUNS folder and every provider key removed
from the environment. An adapter whose library is not importable in this python is SKIPPED with the reason; run
this script again with the python of the environment that has it (EvoPrompt and SAMMO need their own environments,
see the README). ReAPO's and FAPO's loops are driven by the Claude Code CLI, which a dry run cannot replace, so their
tests check the glue only: ReAPO builds the gym project and scores it through its adapter; FAPO builds the tenant in
a temporary stand-in for the FAPO clone, scores the baseline, plays one scripted optimizer round (it writes
variant-002 and evaluates it through the tenant runner) and registers the final pick.

Also checked, with no library needed: the decision-model client (request format, shuffle, cache, refusal, spend cap)
against a fake transport, and the text rules and feedback lines.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
DS = os.environ.get("DOPT_TEST_DS", "b77")                       # or a dataset of your own
DATA = Path(os.environ.get("DOPT_DATA", REPO / "data"))
KEYS = ("OPENROUTER_API_KEY", "OPENROUTER_API_KEY_FILE", "GEMINI_API_KEY", "PERPLEXITY_API_KEY", "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY")

# adapter -> (modules it needs, command line after the script)
ADAPTERS = {
    "gepa": (["gepa"], ["--ds", DS]),
    "textgrad": (["textgrad"], ["--ds", DS]),
    "trace": (["opto"], ["--ds", DS]),
    "mipro": (["dspy"], ["--ds", DS]),
    "protegi": ([], ["--ds", DS]),
    "gepa2026": (["gepa"], ["--ds", DS]),
    "evoprompt": (["promptolution", "pandas"], ["run", "--ds", DS]),
    "sammo": (["sammo", "pyglove"], ["run", "--ds", DS]),
    "reapo": ([], None),                                         # glue test below
    "fapo": ([], None),                                          # glue test below
}


def missing(mods):
    return [m for m in mods if importlib.util.find_spec(m) is None]


def env(runs):
    e = {k: v for k, v in os.environ.items() if k not in KEYS}
    e.update(DOPT_DRY="1", DOPT_RUNS=str(runs), DOPT_CACHE=str(Path(runs) / "cache"), PYTHONHASHSEED="0",
             PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", PYTHONPATH=str(REPO),
             DOPT_SCORER_PYTHON=os.environ.get("DOPT_SCORER_PYTHON", sys.executable),
             CLAUDE_BIN=str(Path(runs) / "no-claude-in-dry-runs"))  # any real Claude Code call fails loudly
    return e


def run(cmd, runs, cwd=REPO, timeout=1800):
    p = subprocess.run(cmd, cwd=str(cwd), env=env(runs), capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout)
    return p.returncode, (p.stdout + p.stderr)


def result_ok(runs, fw):
    f = Path(runs) / DS / fw / "result.json"
    if not f.exists():
        return False, "no result.json"
    r = json.loads(f.read_text(encoding="utf-8"))
    names = json.loads((DATA / DS / "dataset.json").read_text(encoding="utf-8"))["names"]
    if set(r["descriptions"]) != set(names) or not r["instruction"]:
        return False, "result.json lacks options or the instruction"
    if not r.get("dry"):
        return False, "result.json not marked dry"
    return True, f"result.json ok ({r.get('llm_calls')} stub writer calls)"


# ------------------------------------------------------------------------------------------------ library adapters
def test_adapter(fw):
    mods, args = ADAPTERS[fw]
    miss = missing(mods)
    if miss:
        return "SKIP", f"not importable in this python: {', '.join(miss)}"
    with tempfile.TemporaryDirectory() as runs:
        code, out = run([sys.executable, str(REPO / "adapters" / f"{fw}_adapter.py"), *args], runs)
        if code:
            return "FAIL", out[-1500:]
        ok, why = result_ok(runs, fw)
        if fw == "protegi" and ok:                                # the finalize path for a run stopped by hand
            code, out = run([sys.executable, str(REPO / "adapters" / "protegi_finalize.py"), "--ds", DS], runs)
            ok, why = (code == 0, why + "; finalize ok" if code == 0 else out[-800:])
        if fw == "gepa2026" and ok:
            code, out = run([sys.executable, str(REPO / "adapters" / "gepa2026_finalize.py"), "--ds", DS], runs)
            ok, why = (code == 0, why + "; finalize ok" if code == 0 else out[-800:])
        return ("PASS" if ok else "FAIL"), why


# ------------------------------------------------------------------------------------------------ ReAPO glue
def test_reapo():
    """Build the gym project, round-trip the prompt files, score a batch through the gym-side adapter."""
    miss = missing(["langchain_core"])
    with tempfile.TemporaryDirectory() as runs:
        work = Path(runs) / "work"
        code, out = run([sys.executable, str(REPO / "adapters" / "reapo_adapter.py"), "--ds", DS, "--build-only",
                         "--work", str(work), "--n-train", "20"], runs)
        if code:
            return "FAIL", out[-1500:]
        agent = work / "agents" / "b77dm"
        need = ["agent.yaml", "adapter.py", "prompt_files.py", "options.json", "prompts/system_prompt.md",
                "prompts/user_prompt.md", "evaluations/eval-sets/evaluation-set-b77dm_train.json"]
        lack = [f for f in need if not (agent / f).exists()]
        if lack or not (work / "brief.md").exists():
            return "FAIL", f"gym project lacks {lack or 'brief.md'}"
        if miss:
            return "PASS", ("gym project built; gym-side adapter not run (langchain_core not importable here; it "
                            "runs in the ReAPO environment). The loop itself needs Claude Code and is not dry-run.")
        probe = textwrap.dedent(f"""
            import asyncio, json, os, sys
            sys.path.insert(0, {str(agent)!r})
            import adapter
            es = json.load(open({str(agent / 'evaluations/eval-sets/evaluation-set-b77dm_train.json')!r}, encoding='utf-8'))
            sp = open({str(agent / 'prompts/system_prompt.md')!r}, encoding='utf-8').read()
            up = open({str(agent / 'prompts/user_prompt.md')!r}, encoding='utf-8').read()
            async def go():
                evs = es['evaluations'][:5]
                return await asyncio.gather(*(adapter.run(inputs=e['inputs'], system_prompt=sp, user_prompt=up,
                                                          model=None) for e in evs))
            out = asyncio.run(go())
            assert all(o['intent'] in adapter.NAMES for o in out), out
            print(json.dumps(out[:2]))
        """)
        e = env(runs) | dict(DOPT_REPO=str(REPO), DOPT_DS=DS, REAPO_WORK_DIR=str(work))
        p = subprocess.run([sys.executable, "-c", probe], cwd=str(work), env=e, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=600)
        if p.returncode:
            return "FAIL", (p.stdout + p.stderr)[-1500:]
        return "PASS", ("gym project built and 5 datapoints scored through the gym-side adapter; the ReAPO loop "
                        "itself needs Claude Code and is not dry-run")


# ------------------------------------------------------------------------------------------------ FAPO glue
STUB_ROUND = r'''
import json, subprocess, sys
from pathlib import Path
# stand-in for one FAPO optimizer round: write variant-002 and evaluate it like the agent would
root, tenant = Path(sys.argv[1]), sys.argv[2]
v1 = root / "tenants" / tenant / "prompts" / "modules" / "decide" / "variant-001.md"
lines = v1.read_text(encoding="utf-8").splitlines()
k = next(i for i, l in enumerate(lines) if l.startswith("- "))
name = lines[k][2:].split(": ", 1)[0]
lines[k] = f"- {name}: dry stub description written by the scripted round"
v2 = v1.with_name("variant-002.md")
v2.write_text("\n".join(lines) + "\n", encoding="utf-8")
for split in ("train", "val"):
    p = subprocess.run([sys.executable, f"tenants/{tenant}/code/run_eval.py", "--variant", str(v2.relative_to(root)),
                        "--split", split], cwd=root, capture_output=True, text=True, encoding="utf-8")
    print(p.stdout[-400:])
print(json.dumps({"type": "result", "result": "<optimization_status>requirements met</optimization_status>",
                  "num_turns": 1, "total_cost_usd": 0.0, "modelUsage": {"claude-sonnet-dry": {"costUSD": 0.0}}}))
'''


def test_fapo():
    with tempfile.TemporaryDirectory() as runs:
        root = Path(runs) / "fapo_root"
        (root / "scripts").mkdir(parents=True)
        e = dict(FAPO_ROOT=str(root), FAPO_PYTHON=sys.executable)
        script = str(REPO / "adapters" / "fapo_adapter.py")
        for cmd in (["setup", "--fresh", "--train-n", "50"], ["baseline"]):
            p = subprocess.run([sys.executable, script, *cmd, "--ds", DS], cwd=str(REPO), env=env(runs) | e,
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
            if p.returncode:
                return "FAIL", f"{cmd[0]}: " + (p.stdout + p.stderr)[-1500:]
        tenant = f"{DS}_jev"
        (Path(runs) / "stub_round.py").write_text(STUB_ROUND, encoding="utf-8")
        p = subprocess.run([sys.executable, str(Path(runs) / "stub_round.py"), str(root), tenant], cwd=str(root),
                           env=env(runs) | e, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=900)
        if p.returncode:
            return "FAIL", "scripted round: " + (p.stdout + p.stderr)[-1500:]
        cl = Path(runs) / DS / "fapo" / "claude"
        cl.mkdir(parents=True, exist_ok=True)
        (cl / "round-001.jsonl").write_text(p.stdout.strip().splitlines()[-1] + "\n", encoding="utf-8")
        p = subprocess.run([sys.executable, script, "final", "--ds", DS], cwd=str(REPO), env=env(runs) | e,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
        if p.returncode:
            return "FAIL", "final: " + (p.stdout + p.stderr)[-1500:]
        led = [json.loads(x) for x in (root / "tenants" / tenant / "evals" / "ledger.jsonl").read_text(
            encoding="utf-8").splitlines() if x.strip()]
        ok, why = result_ok(runs, "fapo")
        if not ok:
            return "FAIL", why + "\n" + (p.stdout + p.stderr)[-800:]
        return "PASS", (f"tenant built (check_tenant_docs skipped: no FAPO clone), {len(led)} evals in the ledger "
                        "(baseline + one scripted variant), final registered; the FAPO loop itself needs Claude "
                        "Code and is not dry-run")


# ------------------------------------------------------------------------------------------------ core checks
def test_core():
    """Request format, per-item shuffle, cache, refusal and cap of the client, against a fake transport; rules."""
    import numpy as np
    from decision_opt import decision_model as dm
    calls = []

    def fake(url, body, hdr):
        calls.append(body)
        if body["state"] == "refuse me":
            return {"model": "typesafe/jev-1.14-20261014", "answers": {"intent": {"type": "refusal"}}}
        crit = body["questions"]["intent"]["criteria"]
        k = len(crit)
        p = {key: (0.7 if crit[key].startswith("a:") else 0.3 / (k - 1)) for key in crit}
        return {"model": "typesafe/jev-1.14-20261014", "answers": {"intent": {"probabilities": p}},
                "usage": {"cost": 0.001}}

    os.environ.pop("OPENROUTER_API_KEY", None)
    with tempfile.TemporaryDirectory() as d:
        os.environ["OPENROUTER_API_KEY"] = "dry-run-placeholder"   # headers are built but nothing leaves
        try:
            led = dm.Ledger(0.0025, "test", Path(d) / "spend")
            m = dm.DecisionModel("jev", led, transport=fake, cache_dir=Path(d) / "cache")
            opts = ["a: first", "b: second", "c: third"]
            z = dm.shuffled_logits(m, "hello", opts, "Pick one.", seed=123)
            assert np.argmax(z) == 0, z                         # un-shuffled back to canonical order
            b = calls[0]
            assert b["model"] == "typesafe/jev-1.14" and b["provider"] == {"allow_fallbacks": False}
            assert set(b["questions"]["intent"]["criteria"]) == {"o000", "o001", "o002"}
            perm = np.random.default_rng(123).permutation(3)
            assert list(b["questions"]["intent"]["criteria"].values()) == [opts[k] for k in perm]
            dm.shuffled_logits(m, "hello", opts, "Pick one.", seed=123)
            assert len(calls) == 1 and led.cache_hits == 1       # identical request served from the cache
            dm.shuffled_logits(m, "hello again", opts, "Pick one.", seed=5)
            try:
                dm.shuffled_logits(m, "refuse me", opts, "Pick one.", seed=5)
                raise AssertionError("no refusal raised")
            except dm.Refusal:
                pass
            try:
                dm.shuffled_logits(m, "over the cap", opts, "Pick one.", seed=5)
                dm.shuffled_logits(m, "over the cap 2", opts, "Pick one.", seed=5)
                raise AssertionError("cap not enforced")
            except dm.BudgetExceeded:
                pass
            for f in (Path(d) / "cache").rglob("*.json"):
                assert "dry-run-placeholder" not in f.read_text(encoding="utf-8")   # no key on disk
        finally:
            os.environ.pop("OPENROUTER_API_KEY", None)
    os.environ["DOPT_DRY"] = "1"
    from decision_opt import core as Cc
    with tempfile.TemporaryDirectory() as d:
        Cc.RUNS = Path(d)
        R = Cc.Run(DS, "check")
        long = " ".join(["word"] * 31)
        assert R.bad_text(long, 30) == "31 words, the limit is 30"
        assert R.bad_text("", 30) == "empty"
        cand = {"instruction": R.instr0} | dict(R.seed)
        assert Cc.candidate_violation(R, cand) == ""            # unchanged text is never checked
        cand[R.names[0]] = long
        assert Cc.candidate_violation(R, cand) == f"{R.names[0]}: 31 words, the limit is 30"
        i = R.train[0]
        desc = dict(R.seed)
        g = R.gold[i]
        wrong = (g + 1) % len(R.names)
        line = Cc.feedback_line(R, i, {i: wrong}, {i: 0.25}, desc)
        assert line == (f"Wrong: the model chose {R.names[wrong]} (description: \"{desc[R.names[wrong]]}\"), but the "
                        f"correct option is {R.names[g]} (description: \"{desc[R.names[g]]}\"); p(correct) 0.25.")
        assert Cc.feedback_line(R, i, {i: g}, {i: 0.9}, desc) == "Correct (p(correct) 0.90)."
    return "PASS", "client request format, shuffle, cache, refusal, cap; text rules; feedback lines"


def main(which):
    rows = [("core", *test_core())] if not which or "core" in which else []
    for fw in ADAPTERS:
        if which and fw not in which:
            continue
        t = {"reapo": test_reapo, "fapo": test_fapo}.get(fw) or (lambda fw=fw: test_adapter(fw))
        try:
            status, why = t()
        except Exception as e:                                   # noqa: BLE001
            status, why = "FAIL", f"{type(e).__name__}: {e}"
        rows.append((fw, status, why))
        print(f"{fw:10s} {status:4s}  {why.strip().splitlines()[-1] if status != 'FAIL' else why}", flush=True)
    print(f"\npython {sys.version.split()[0]} ({sys.executable})")
    for fw, status, why in rows:
        print(f"  {fw:10s} {status}")
    return 1 if any(s == "FAIL" for _, s, _ in rows) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
