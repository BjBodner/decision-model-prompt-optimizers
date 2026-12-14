"""Short import name for agents-gym-core's callable loop (copied to the gym project root, which is on PYTHONPATH).

The testbed nests results under <loop name>/<loop key>/, both of which start with the loop's dotted path; the full
path `agents_gym_core.loops.callable_loop.create_callable_graph` pushed every result file past Windows' 260-character
limit. `fw2loop.g` is the same function.
"""
from agents_gym_core.loops.callable_loop import create_callable_graph as g  # noqa: F401
