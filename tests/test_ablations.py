"""Quick check that the PCE controls run and report before/after-repair results.

    python tests/test_ablations.py            (from the repo root; one small instance)

For the real comparison use the sweep:
    python run_sweep.py --solvers pce pce_free pce_random random_ls --sizes 50 100 200
    python summarize.py results/sweep.csv
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from portfolio_generator import generate  # noqa: E402
from pohack.encodings.pce import PCELoss  # noqa: E402
from pohack.solvers import SOLVERS  # noqa: E402
from pohack.solvers.classical import bruteforce  # noqa: E402


def test_same_loss():
    """pce and pce_free optimise the same function of t = tanh(alpha <Pi>)."""
    inst = generate(50, 0)
    L = PCELoss(inst, layers=2)
    th = np.random.default_rng(0).normal(size=L.ansatz.n_params)
    t = np.tanh(L.alpha * L.correlators(th))
    assert np.isclose(L(th, need_grad=False), L.loss_t(t)[0])


def test_contract(n=50, seed=0):
    inst = generate(n, seed)
    f_opt = inst.objective(bruteforce(inst)["x"])
    for name in ("pce", "pce_free", "pce_random", "random_ls"):
        r = SOLVERS[name](inst, seed=seed)
        for key in ("x", "x_raw", "qubits", "encoding", "constraints"):
            assert key in r, (name, key)
        assert inst.is_feasible(r["x"]), name
        raw_ok = inst.is_feasible(r["x_raw"])
        raw_gap = (inst.objective(r["x_raw"]) - f_opt) / abs(f_opt) * 100
        gap = (inst.objective(r["x"]) - f_opt) / abs(f_opt) * 100
        print(f"n={n} seed={seed} {name:10s} qubits={r['qubits']:2d} | before repair: feasible={raw_ok!s:5} "
              f"gap={raw_gap:7.2f}% | after repair: gap={gap:5.2f}%")


if __name__ == "__main__":
    test_same_loss()
    print("pce and pce_free use the same loss: OK")
    test_contract()
