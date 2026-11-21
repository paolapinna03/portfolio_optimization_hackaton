"""Checks for the PCE encoding and solver.

    python tests/test_pce.py            (from the repo root)

1. Simulator: correlators match a dense-matrix reference; adjoint gradient == finite differences.
2. Qubit counts for the official sizes.
3. n = 50, seeds 0..4: PCE raw / repaired vs brute force, against the random_ls ablation.
"""
import os
import sys
import time
from functools import reduce

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from portfolio_generator import generate  # noqa: E402
from pohack.encodings.pce import Ansatz, PauliTable, PCELoss, n_qubits_for, pauli_strings  # noqa: E402
from pohack.solvers.classical import bruteforce, random_ls  # noqa: E402
from pohack.solvers.pce import pce  # noqa: E402

PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]),
         "Z": np.diag([1, -1])}


def dense(label, qubits, nq):
    ops = ["I"] * nq
    for p, q in zip(label, qubits):
        ops[q] = p
    return reduce(np.kron, [PAULI[o] for o in reversed(ops)])  # little-endian: qubit 0 = last factor


def test_simulator():
    rng = np.random.default_rng(1)
    nq = 5
    strings = pauli_strings(30, nq)
    table = PauliTable(strings, nq)
    psi = rng.normal(size=2 ** nq) + 1j * rng.normal(size=2 ** nq)
    psi /= np.linalg.norm(psi)
    ref = np.array([np.vdot(psi, dense(l, q, nq) @ psi).real for l, q in strings])
    assert np.allclose(table.expvals(psi), ref)
    g = rng.normal(size=len(strings))
    O = sum(gi * dense(l, q, nq) for gi, (l, q) in zip(g, strings))
    assert np.allclose(table.apply_sum(g, psi), O @ psi)
    # gate conventions vs dense matrices
    an = Ansatz(nq, 2)
    th = rng.normal(size=an.n_params)
    U = np.eye(2 ** nq, dtype=complex)
    for op in an.ops:
        if op[0] == "cz":
            U = np.diag(op[1]) @ U
        else:
            kind, q, p = op
            P = dense("Y" if kind == "ry" else "Z", (q,), nq)
            U = (np.cos(th[p] / 2) * np.eye(2 ** nq) - 1j * np.sin(th[p] / 2) * P) @ U
    assert np.allclose(an.state(th), U[:, 0])


def test_gradient():
    inst = generate(50, 0)
    loss = PCELoss(inst, layers=2)
    th = np.random.default_rng(0).normal(size=loss.ansatz.n_params)
    L, g = loss(th)
    eps = 1e-6
    fd = np.array([(loss(th + eps * e, False) - loss(th - eps * e, False)) / (2 * eps)
                   for e in np.eye(len(th))[:12]])
    assert np.allclose(g[:12], fd, rtol=1e-4, atol=1e-7), (g[:12], fd)


if __name__ == "__main__":
    test_simulator(); print("simulator == dense reference: OK")
    test_gradient(); print("adjoint gradient == finite differences: OK")
    print("qubits (k=3):", {n: n_qubits_for(n) for n in (10, 20, 50, 100, 200, 500, 1000, 10000)})
    print()
    rows = []
    for seed in range(5):
        inst = generate(50, seed)
        f_opt = inst.objective(bruteforce(inst)["x"])
        t = time.time()
        r = pce(inst, seed=seed)
        tp = time.time() - t
        rl = random_ls(inst, seed=seed)
        gap = lambda x: (inst.objective(x) - f_opt) / abs(f_opt) * 100  # noqa: E731
        row = dict(seed=seed, raw_feas=inst.is_feasible(r["x_raw"]), raw_gap=gap(r["x_raw"]),
                   gap=gap(r["x"]), feas=inst.is_feasible(r["x"]), rnd_raw_feas=inst.is_feasible(rl["x_raw"]),
                   rnd_raw_gap=gap(rl["x_raw"]), rnd_gap=gap(rl["x"]), t=tp, qubits=r["qubits"],
                   sign_card=r["extra"]["sign_readout_card"])
        rows.append(row)
        print(f"n=50 seed={seed} qubits={r['qubits']} | PCE raw: feasible={row['raw_feas']!s:5} gap={row['raw_gap']:6.2f}% "
              f"| PCE+repair: gap={row['gap']:5.2f}% | random raw: feasible={row['rnd_raw_feas']!s:5} "
              f"gap={row['rnd_raw_gap']:6.2f}% | random+repair: gap={row['rnd_gap']:5.2f}% | {tp:.1f}s "
              f"| sign readout picks {row['sign_card']} (K={inst.K})")
    m = lambda k: np.mean([r[k] for r in rows])  # noqa: E731
    print(f"\nmean: PCE raw gap {m('raw_gap'):.2f}% (feasible {sum(r['raw_feas'] for r in rows)}/5), "
          f"PCE+repair {m('gap'):.2f}%, random raw {m('rnd_raw_gap'):.2f}%, random+repair {m('rnd_gap'):.2f}%")
