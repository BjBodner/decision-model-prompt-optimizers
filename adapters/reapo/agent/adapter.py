"""ReAPO "your own Python agent" adapter for the decision model (Jev 1.14), optimizer key 'reapo'.

The gym testbed calls run() once per training datapoint, with the CURRENT prompt files:
  system_prompt  = the instruction the decision model reads (<= 150 words)
  user_prompt    = the options, one `name: description` per line (<= 30 words per description)
Nothing here calls a language model. Decisions come only from the study's scorer, run as a subprocess
(`python -m decision_opt.score train --ds <ds> --fw reapo --cand <file> --ids ...`), which applies the study's text
rules, its scorer cache, seeded option shuffles and the per-run search cap. Calls that arrive together (the testbed
runs up to 50 datapoints at once) are batched into one scorer call per prompt version.

Per datapoint it returns {intent: chosen option, p_gold: probability of the gold option, note: rule/parse problems}
and records one synthetic LLM span (instruction, request -> chosen option, p(gold)), so that ReAPO's
get_agent_messages tool shows the decision for that request. The span is a trace record only: its "model" is a stub
that returns the text the scorer already produced.

Environment (set by adapters/reapo_adapter.py): DOPT_SCORER_PYTHON, DOPT_REPO, DOPT_DS, REAPO_WORK_DIR; DOPT_DRY
passes through.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

FW = "reapo"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                                  # the testbed does not put the agent dir on the path
import prompt_files  # noqa: E402

NAMES: list[str] = json.loads((HERE / "options.json").read_text(encoding="utf-8"))
WINDOW = float(os.environ.get("REAPO_BATCH_WINDOW", "0.5"))     # seconds of quiet before a batch is scored
TMP = Path(os.environ.get("REAPO_WORK_DIR", str(HERE))) / "candidates"


def parse(system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], str]:
    return prompt_files.parse(system_prompt, user_prompt, NAMES)


def missing_note(cand: dict[str, Any]) -> str:
    miss = prompt_files.missing(cand, NAMES)
    return f"{len(miss)} options missing from the user prompt were scored with their seed text: {miss[:10]}" if miss else ""


# ----------------------------------------------------------------------------------------------- batched scoring
def _score_sync(cand: dict[str, Any], ids: list[int]) -> dict[str, Any]:
    TMP.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(cand, ensure_ascii=False, sort_keys=True)
    f = TMP / f"cand_{hashlib.sha256(blob.encode()).hexdigest()[:16]}.json"
    f.write_text(blob, encoding="utf-8")
    cmd = [os.environ["DOPT_SCORER_PYTHON"], "-m", "decision_opt.score", "train", "--ds", os.environ["DOPT_DS"],
           "--fw", FW, "--cand", str(f), "--ids", ",".join(str(i) for i in ids)]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=os.environ["DOPT_REPO"])
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=os.environ["DOPT_REPO"], env=env)
    lines = [ln for ln in p.stdout.splitlines() if ln.strip().startswith("{")]
    if p.returncode or not lines:
        raise RuntimeError(f"scorer failed (exit {p.returncode}): {(p.stderr or p.stdout)[-800:]}")
    return json.loads(lines[-1])


class _Batcher:
    """Collects concurrent run() calls for the same prompt version and scores them in one scorer call."""

    def __init__(self) -> None:
        self.pending: dict[str, dict[str, Any]] = {}

    async def get(self, cand: dict[str, Any], item: int) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        key = json.dumps(cand, sort_keys=True)
        entry = self.pending.get(key)
        if entry is None:
            entry = self.pending[key] = {"cand": cand, "items": {}, "last": loop.time()}
            entry["task"] = asyncio.ensure_future(self._flush(key))   # referenced, so it is not collected
        fut = loop.create_future()
        entry["items"].setdefault(item, []).append(fut)
        entry["last"] = loop.time()
        return await fut

    async def _flush(self, key: str) -> None:
        loop = asyncio.get_running_loop()
        while (wait := self.pending[key]["last"] + WINDOW - loop.time()) > 0:
            await asyncio.sleep(wait)
        entry = self.pending.pop(key)
        try:
            res = await asyncio.to_thread(_score_sync, entry["cand"], sorted(entry["items"]))
            err = None
        except Exception as e:                                   # noqa: BLE001 - surfaced per datapoint
            res, err = None, e
        for futs in entry["items"].values():
            for f in futs:
                if not f.done():
                    f.set_exception(err) if err else f.set_result(res)


BATCH = _Batcher()


# ----------------------------------------------------------------------------------------------- trace record
class DecisionTrace(BaseChatModel):
    """Stub chat model: returns `reply`. Used only so the testbed records the decision as an LLM span."""

    reply: str = ""
    model_name: str = "jev-1.14 decision model (scored by the study's scorer)"

    @property
    def _llm_type(self) -> str:
        return "decision-trace"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:  # noqa: ANN001
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply))])


async def _trace(instr: str, request: str, reply: str) -> None:
    try:
        await DecisionTrace(reply=reply).ainvoke([
            SystemMessage(content=instr),
            HumanMessage(content=f"Request: {request}\n\n[Then the {len(NAMES)} options of the user prompt, one "
                                 "`name: description` per line, in a seeded per-request order.]"),
        ])
    except Exception:                                            # noqa: BLE001 - tracing must never fail a run
        pass


# ----------------------------------------------------------------------------------------------- entrypoint
async def run(*, inputs: dict, system_prompt: str, user_prompt: str, model) -> dict:  # noqa: ANN001, ARG001
    item, request = int(inputs["item_id"]), inputs["request"]
    cand, problem = parse(system_prompt, user_prompt)
    if problem:
        out = {"intent": "REJECTED", "p_gold": 0.0, "note": f"prompt not scored: {problem}"}
    else:
        res = await BATCH.get(cand, item)
        if not res.get("ok"):
            if res.get("budget_exhausted"):
                raise RuntimeError("search budget exhausted: no more scoring in this run")
            out = {"intent": "REJECTED", "p_gold": 0.0, "note": f"candidate rejected by the scorer: {res.get('why')}"}
        else:
            r = res["per_item"][str(item)]
            out = {"intent": r["pred"], "p_gold": float(r["p_gold"]), "note": missing_note(cand)}
    reply = f"Chosen option: {out['intent']}\nProbability given to the gold option: {out['p_gold']:.3f}"
    if out["note"]:
        reply += f"\nNote: {out['note']}"
    await _trace(" ".join((system_prompt or "").split()), request, reply)
    return out
