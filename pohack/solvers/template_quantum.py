"""Template for a quantum solver (copy this file, e.g. to qaoa_xy.py or pce.py).

Contract (see pohack/core.py):
    solve(inst, seed=0, time_limit=None, **kw) -> dict with
        "x"           final 0/1 portfolio (after the common repair + local search)
        "x_raw"       best portfolio read from the circuit BEFORE repair  <- report it!
        "qubits"      number of qubits
        "encoding"    e.g. "one-qubit-per-asset" or "PCE k=2, N=27"
        "constraints" how each constraint is enforced
        "extra"       anything useful: layers, iterations, circuit depth, final energy ...

Register it in pohack/solvers/__init__.py, then:
    python run_sweep.py --solvers my_solver sa random_ls --sizes 10 20
"""
import numpy as np

from ...repair import repair_and_polish  # noqa: F401  (three dots: pohack/solvers/ -> pohack/)


def solve(inst, seed=0, time_limit=None):
    rng = np.random.default_rng(seed)

    # 1) build your Hamiltonian / loss from inst.mu, inst.B, inst.d, inst.price, inst.sector,
    #    inst.K, inst.budget, inst.sector_cap   (pohack.core.coeffs gives the official scaling)
    # 2) optimise the variational circuit on a noise-free simulator
    # 3) read out the best bitstring(s)
    x_raw = np.zeros(inst.n, int)
    x_raw[rng.choice(inst.n, inst.K, replace=False)] = 1   # placeholder

    x = repair_and_polish(inst, x_raw)
    return {
        "x": x,
        "x_raw": x_raw,
        "qubits": inst.n,
        "encoding": "one-qubit-per-asset",
        "constraints": "card: ...; budget: ...; sector: ...",
        "extra": {},
    }
