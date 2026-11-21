"""Checks for the one-qubit-per-asset encoding.

    python tests/test_ising.py          (from the repo root)

1. Ising coefficients give exactly the same energies as the QUBO.
2. Where is the brute-force optimum in the spectrum of H?  (n = 10 and 20, seeds 0..4)
   Three variants:
     unbalanced + card penalty  -> n qubits, standard X mixer
     unbalanced, no card term   -> n qubits, XY mixer (search space |x| = K only)
     slack + card penalty       -> n + nb qubits, exact budget
3. CVaR sanity.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from portfolio_generator import generate  # noqa: E402
from pohack.encodings.ising import (all_bitstrings, build_qubo, cvar, default_weights,  # noqa: E402
                                    from_hamiltonian, ising_energies, qubo_energies, qubo_to_ising)
from pohack.hamiltonian import build_qubo as build_qubo_paola  # noqa: E402
from pohack.solvers.classical import bruteforce  # noqa: E402


def min_over_slack(Q, c, const, X, n):
    """For every asset bitstring x (rows of X): min over slack bits y of H(x, y)."""
    nb = Q.shape[0] - n
    Y = all_bitstrings(nb).astype(float)
    Qxx, Qxy, Qyy = Q[:n, :n], Q[:n, n:], Q[n:, n:]
    Ey = np.einsum("bi,ij,bj->b", Y, Qyy, Y) + Y @ c[n:]
    out = np.empty(len(X))
    for s in range(0, len(X), 32768):
        Xc = X[s:s + 32768].astype(float)
        Ex = np.einsum("bi,ij,bj->b", Xc, Qxx, Xc) + Xc @ c[:n] + const
        out[s:s + 32768] = Ex + ((2 * Xc @ Qxy) @ Y.T + Ey[None, :]).min(1)
    return out


VARIANTS = {"unbalanced+card (X mixer)": dict(card=True, budget_mode="unbalanced"),
            "unbalanced, XY mixer": dict(card=False, budget_mode="unbalanced"),
            "slack+card (exact budget)": dict(card=True, budget_mode="slack"),
            # Paola's pohack/hamiltonian.py, as used by qaoa_xy (pairwise budget conflicts)
            "Paola pairwise, XY mixer": dict(card=False, paola=dict(lam_card=0.0, lam_budget=None,
                                                                    lam_pairs="auto")),
            "Paola unbalanced, XY mixer": dict(card=False, paola=dict(lam_card=0.0))}


def check(n, seed, X, verbose=True):
    inst = generate(n, seed)
    x_opt = bruteforce(inst)["x"]
    i_opt = int(np.flatnonzero((X == x_opt).all(1))[0])
    f_opt = inst.objective(x_opt)
    out = {}
    for name, kw in VARIANTS.items():
        if "paola" in kw:
            Q, c, const = from_hamiltonian(build_qubo_paola(inst, **kw["paola"]))
        else:
            w = default_weights(inst, card=kw["card"])
            Q, c, const = build_qubo(inst, w, **kw)
        nq = Q.shape[0]
        if nq <= 16:  # (1) Ising == QUBO on the full register
            Xf = all_bitstrings(nq)
            h, J, off = qubo_to_ising(Q, c, const)
            assert np.allclose(qubo_energies(Q, c, const, Xf), ising_energies(h, J, off, 1 - 2 * Xf.astype(float)))
        E = min_over_slack(Q, c, const, X, n) if nq > n else qubo_energies(Q, c, const, X)
        if not kw["card"]:
            E = np.where(X.sum(1) == inst.K, E, np.inf)
        i_min = int(np.argmin(E))
        x_min = X[i_min]
        feas = inst.is_feasible(x_min)
        gap = (inst.objective(x_min) - f_opt) / abs(f_opt) * 100
        r = dict(qubits=nq, ground_is_opt=i_min == i_opt, feasible=feas, gap=gap,
                 rank=int((E < E[i_opt]).sum()))
        out[name] = r
        if verbose:
            print(f"n={n:2d} seed={seed} {name:27s} qubits={nq:2d} ground=opt:{r['ground_is_opt']!s:5} "
                  f"feasible:{feas!s:5} gap={gap:6.2f}%  states below opt={r['rank']}")
    return out


def test_objective_exact():
    """With all penalties off, H * scale must equal the official objective on every x."""
    from pohack.encodings.ising import Weights
    for n, seed in ((10, 0), (10, 3), (20, 1)):
        inst = generate(n, seed)
        w = Weights(scale=1.0, lam_card=0, lam1_budget=0, lam2_budget=0, lam1_sector=0, lam2_sector=0)
        Q, c, const = build_qubo(inst, w, card=False)
        X = np.random.default_rng(0).integers(0, 2, (200, n))
        f = np.array([inst.objective(x) for x in X])
        assert np.allclose(qubo_energies(Q, c, const, X), f, atol=1e-12), "QUBO != official objective"
        # each penalty alone must equal its formula
        p_med = float(np.median(inst.price))
        h = (inst.budget - X @ inst.price) / p_med
        w = Weights(scale=1.0, lam_card=2.0, lam1_budget=0.7, lam2_budget=0.3, lam1_sector=0, lam2_sector=0)
        Q, c, const = build_qubo(inst, w, card=True)
        expect = f + 2.0 * (X.sum(1) - inst.K) ** 2 - 0.7 * h + 0.3 * h ** 2
        assert np.allclose(qubo_energies(Q, c, const, X), expect, atol=1e-9), "penalty terms wrong"


def test_paola_matches():
    """Paola's QUBO (no penalties) == official objective / her scale, and her to_ising()
    agrees with qubo_to_ising() here."""
    for n, seed in ((10, 0), (20, 2)):
        inst = generate(n, seed)
        qb = build_qubo_paola(inst, lam_card=0.0, lam_budget=None, lam_sector=None)
        X = np.random.default_rng(1).integers(0, 2, (200, n))
        f = np.array([inst.objective(x) for x in X])
        Q, c, const = from_hamiltonian(qb)
        assert np.allclose(qubo_energies(Q, c, const, X) * qb.scale, f, atol=1e-12)
        qb = build_qubo_paola(inst, lam_card=2.0, lam_pairs="auto")
        Q, c, const = from_hamiltonian(qb)
        h1, J1, o1 = qb.to_ising()
        h2, J2, o2 = qubo_to_ising(Q, c, const)
        assert np.allclose(h1, h2) and np.allclose(np.triu(J1, 1), np.triu(J2, 1)) and np.isclose(o1, o2)


def test_cvar():
    e = np.array([3.0, 1.0, 2.0, 4.0])
    assert cvar(e, alpha=1.0) == e.mean()
    assert cvar(e, alpha=0.25) == 1.0
    assert abs(cvar(e, np.array([0.1, 0.1, 0.4, 0.4]), alpha=0.3) - (0.1 * 1 + 0.2 * 2) / 0.3) < 1e-12


if __name__ == "__main__":
    test_cvar()
    test_objective_exact()
    print("QUBO == official objective: OK")
    test_paola_matches()
    print("Paola's hamiltonian.py == official objective, Ising forms agree: OK")
    t = time.time()
    summary = {k: [] for k in VARIANTS}
    for n in (10, 20):
        X = all_bitstrings(n)
        for seed in range(5):
            for k, v in check(n, seed, X).items():
                summary[k].append(v)
    print()
    for k, rs in summary.items():
        print(f"{k:27s} ground=optimum {sum(r['ground_is_opt'] for r in rs)}/{len(rs)}, "
              f"feasible {sum(r['feasible'] for r in rs)}/{len(rs)}, "
              f"mean gap {np.mean([r['gap'] for r in rs]):.2f}%, max gap {max(r['gap'] for r in rs):.2f}%")
    print(f"[{time.time() - t:.1f}s]")
