"""Solver registry. Add your solver here so run_sweep.py can find it by name.

Each entry maps a name to solve(inst, seed=0, time_limit=None, **kw) -> dict
(see pohack/core.py for the returned keys).
"""
from .classical import (bruteforce, greedy_ls, miqp_gurobi, miqp_scip, random_ls,
                        simulated_annealing)
from .pce import pce
from .pce_ablations import pce_free, pce_random

SOLVERS = {
    "bruteforce": bruteforce,
    "greedy_ls": greedy_ls,
    "random_ls": random_ls,
    "sa": simulated_annealing,
    "miqp_scip": miqp_scip,      # open source, no size limit
    "miqp": miqp_gurobi,         # free pip licence stops at n=100; academic licence lifts it
    "qaoa_xy": None,    # filled below (imports PennyLane lazily)
    "pce": pce,         # Pauli Correlation Encoding k=3 (pohack/solvers/pce.py)
    "pce_free": pce_free,       # control: same loss, no circuit (pce_ablations.py)
    "pce_random": pce_random,   # control: pce circuit, random untrained parameters
}


def _qaoa_xy(inst, seed=0, time_limit=None, **kw):
    from .qaoa_xy import solve
    return solve(inst, seed=seed, time_limit=time_limit, **kw)


SOLVERS["qaoa_xy"] = _qaoa_xy
