"""Windows fixes for agents-gym-core (installed into the ReAPO venv as dopt_reapo_wincompat + a .pth line).

Active only when REAPO_WINCOMPAT=1 (set by adapters/reapo_adapter.py for its own processes) and on Windows. Two
upstream assumptions of POSIX paths break the framework there:

1. The testbed writes each run under experiments/<exp>/<agent>/<version>/<loop>/<loop_key>/, and
   LoopDetails.loop_key contains "model:<name>". ':' is not allowed in a Windows path component (WinError 123), so
   every datapoint run fails. Fix: ':' -> '=' in loop_key.
2. The MCP tools build agent-relative paths with str(path.relative_to(agent_dir)), which gives backslashes on Windows,
   and helpers._valid_relative_path rejects any backslash, so update_prompt answers "Refused: prompt path is not within
   the selected agent" for every prompt. Fix: helpers._resolve_agent_path turns '\\' into '/' before the same checks
   (no ':' or NUL, not absolute, no '..', and the resolved path must stay inside the agent directory).

Each fix is applied as soon as its module is imported; nothing else changes.
"""
import importlib.abc
import importlib.machinery
import os
import sys


def _patch_types(module):
    prop = module.LoopDetails.loop_key
    if getattr(prop.fget, "_dopt_wincompat", False):
        return
    fixed = property(lambda self: prop.fget(self).replace(":", "="))
    fixed.fget._dopt_wincompat = True
    type.__setattr__(module.LoopDetails, "loop_key", fixed)


def _patch_helpers(module):
    orig = module._resolve_agent_path
    if getattr(orig, "_dopt_wincompat", False):
        return

    def _resolve_agent_path(agent_dir, relative):
        if isinstance(relative, str) and "\\" in relative:
            relative = relative.replace("\\", "/")
        return orig(agent_dir, relative)
    _resolve_agent_path._dopt_wincompat = True
    module._resolve_agent_path = _resolve_agent_path


PATCHES = {
    "agents_gym_core.loops.types": _patch_types,
    "agents_gym_core.prompt_optimization.mcp_tools.helpers": _patch_helpers,
}


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        patch = PATCHES.get(name)
        if patch is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return spec
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            patch(module)
        spec.loader.exec_module = exec_module
        return spec


if os.name == "nt" and os.environ.get("REAPO_WINCOMPAT") == "1":
    for _name, _patch in PATCHES.items():
        if _name in sys.modules:
            _patch(sys.modules[_name])
    sys.meta_path.insert(0, _Hook())
