"""The optimizer LLM: Claude Sonnet through Claude Code's headless mode (`claude -p`), as in every run of the paper.

No Anthropic API key is read here; the installed Claude Code CLI uses its own login. Set CLAUDE_BIN if `claude` is
not on PATH. Each call runs with no tools and no saved session, and is logged (prompt, reply, model, duration, cost
fields Claude Code reports) to the given log path.

    obj, meta = write_json(prompt, model="sonnet", log_path=...)   # the reply must be one JSON object
    text, meta = write_raw(prompt, model="sonnet", log_path=...)   # the calling library parses the reply

In dry mode (DOPT_DRY=1) the adapters never call this module; they use their own stub writers.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

SYSTEM = ("You are a careful writer of option descriptions for a text-classification experiment. "
          "Reply with exactly one JSON object and nothing else: no prose, no code fences.")
RAW_SYSTEM = ("You are the optimizer model inside a prompt-optimization library. Follow the instructions in the "
              "user's message exactly, including the output format it asks for.")
META_KEYS = ("model", "duration_ms", "total_cost_usd", "num_turns", "is_error")


def claude_bin() -> str:
    exe = os.environ.get("CLAUDE_BIN") or shutil.which("claude")
    if not exe:
        raise RuntimeError("Claude Code CLI not found: install it or set CLAUDE_BIN")
    return exe


def _extract_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError(f"no JSON object in reply: {text[:200]!r}")
    return json.loads(text[start:end + 1])


def _run(prompt, model, system, timeout):
    cmd = [claude_bin(), "-p", "--model", model, "--output-format", "json", "--tools", "", "--no-session-persistence",
           "--system-prompt", system]
    return subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", timeout=timeout)


def _log(log_path, rec):
    if log_path:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")


def write_json(prompt: str, model: str = "sonnet", log_path=None, timeout: int = 600, retries: int = 2):
    last = None
    for attempt in range(retries + 1):
        r = _run(prompt, model, SYSTEM, timeout)
        try:
            env = json.loads(r.stdout)
            reply = env.get("result", "")
            obj = _extract_json(reply)
            meta = {k: env.get(k) for k in META_KEYS} | {"requested_model": model, "attempt": attempt}
            _log(log_path, {"prompt": prompt, "reply": reply, "parsed": obj, "meta": meta})
            return obj, meta
        except (ValueError, json.JSONDecodeError) as e:
            last = f"{e}; stderr: {r.stderr[:300]}"
    raise RuntimeError(f"headless writer failed after {retries + 1} attempts: {last}")


def write_raw(prompt: str, model: str = "sonnet", log_path=None, system: str = RAW_SYSTEM, timeout: int = 600,
              retries: int = 2):
    last = None
    for attempt in range(retries + 1):
        r = _run(prompt, model, system, timeout)
        try:
            env = json.loads(r.stdout)
            reply = env.get("result", "")
            if env.get("is_error") or not reply.strip():
                raise ValueError(f"empty or error reply: {reply[:200]!r}")
            meta = {k: env.get(k) for k in META_KEYS} | {"requested_model": model, "attempt": attempt}
            _log(log_path, {"prompt": prompt, "reply": reply, "meta": meta})
            return reply, meta
        except (ValueError, json.JSONDecodeError) as e:
            last = f"{e}; stderr: {r.stderr[:300]}"
    raise RuntimeError(f"headless writer failed after {retries + 1} attempts: {last}")
