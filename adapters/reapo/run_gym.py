"""Runs `gym optimize` (ReAPO, agents-gym-core) on the decision-model gym project, inside the ReAPO venv.

Usage (adapters/reapo_adapter.py builds the command):
  <reapo venv python> run_gym.py <project dir> <brief.md> <gym optimize arguments...>

The only change to the framework's own loop: the released `full` skill prompt is loaded as usual and the task brief
(brief.md) is appended to it, so the optimizer knows the target is a decision model and knows the study's text rules.
Everything else (the claude engine, its 20 MCP tools, round snapshots, best-on-train restore) is agents-gym-core's
code, unchanged. If the session ends early (Claude Code budget, error, wall clock), gym optimize only reports the
best round; this wrapper then applies the framework's own restore_best_round, so the prompt files always hold the
best-on-train prompts when it returns.
"""
import sys
from pathlib import Path

from agents_gym_core.project import ProjectDirectoryProvider
from agents_gym_core.prompt_optimization import main as gym_optimize
from agents_gym_core.prompt_optimization.best_round import restore_best_round
from agents_gym_core.prompt_optimization.mcp_tools.helpers import optimization_context
from agents_gym_core.prompt_optimization.react_optimizer import prompts


def main() -> None:
    project, brief_file, *argv = sys.argv[1:]
    project = Path(project).resolve()
    sys.path.insert(0, str(project))                # fw2loop.py (agent.yaml's loop) lives in the project root
    brief = Path(brief_file).read_text(encoding="utf-8").strip()
    released = prompts._load_skill

    def skill_with_brief(name: str = prompts.DEFAULT_SKILL) -> str:
        return released(name) + "\n\n" + brief

    prompts._load_skill = skill_with_brief       # run_claude imports it from this module at call time
    provider = ProjectDirectoryProvider(project)
    try:
        gym_optimize.main(argv, directory_provider=provider)
    finally:
        agent = argv[0].split(":")[0]
        for ws in sorted(project.glob(f"tmp_*_{agent}_*")):
            if not (ws / "best_round.json").exists():
                with optimization_context(provider):
                    restore_best_round(ws, agent)


if __name__ == "__main__":
    main()
