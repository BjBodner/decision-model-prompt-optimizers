"""The two prompt files ReAPO edits <-> a candidate. Shared by adapter.py (gym side) and adapters/reapo_adapter.py.

system_prompt.md = the instruction; user_prompt.md = one `name: description` line per option. No dependencies.
"""
from __future__ import annotations


def render(instruction: str, descriptions: dict[str, str], names: list[str]) -> tuple[str, str]:
    return instruction.strip() + "\n", "".join(f"{n}: {descriptions[n]}\n" for n in names)


def parse(system_prompt: str, user_prompt: str, names: list[str]) -> tuple[dict, str]:
    """-> ({"instruction", "descriptions"}, problem). Unknown option names are kept (the scorer rejects them);
    options left out are absent (the scorer scores them with their starting text)."""
    canon = {n.casefold(): n for n in names}
    desc: dict[str, str] = {}
    for k, line in enumerate((user_prompt or "").splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        name, sep, text = s.partition(":")
        if not sep:
            return {}, f"user prompt line {k} is not `name: description`: {s[:80]!r}"
        key = canon.get(name.strip().casefold(), name.strip())
        if key in desc:
            return {}, f"option {key!r} appears twice in the user prompt"
        desc[key] = " ".join(text.split())
    return {"instruction": " ".join((system_prompt or "").split()), "descriptions": desc}, ""


def missing(cand: dict, names: list[str]) -> list[str]:
    return [n for n in names if n not in cand.get("descriptions", {})]
