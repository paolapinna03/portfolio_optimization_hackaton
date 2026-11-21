"""Qiskit / PennyLane adapters: same energies and same bit order as our numpy QUBO.

    python tests/test_adapters.py       (needs qiskit and pennylane installed)

Also runs a tiny XY-mixer QAOA (p=2, Dicke start, CVaR) on n=10 with Qiskit's Statevector,
as a usage example for the QAOA team.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from portfolio_generator import generate  # noqa: E402
from pohack.encodings.ising import (all_bitstrings, bits_to_x, build_qubo, cvar, default_weights,  # noqa: E402
                                    dicke_state, probs_to_energies, qubo_energies, qubo_to_ising,
                                    to_pennylane, to_sparse_pauli_op, xy_mixer_pennylane, xy_mixer_qiskit)
from pohack.solvers.classical import bruteforce  # noqa: E402

n = 10
inst = generate(n, 0)
Q, c, const = build_qubo(inst, default_weights(inst, card=False), card=False)
h, J, off = qubo_to_ising(Q, c, const)
E_ref = qubo_energies(Q, c, const, all_bitstrings(n))

# Qiskit: diagonal of the operator in Qiskit's (little-endian) basis order
op = to_sparse_pauli_op(h, J, off)
diag_q = np.real(np.diag(op.to_matrix(sparse=True).toarray()))
assert np.allclose(diag_q, E_ref), "Qiskit operator != QUBO"
assert np.allclose(probs_to_energies(Q, c, const, n, big_endian=False), diag_q)
print("Qiskit SparsePauliOp: energies match, little-endian OK")

# PennyLane: matrix is big-endian (wire 0 = most significant bit)
import pennylane as qml  # noqa: E402
H = to_pennylane(h, J, off)
diag_p = np.real(np.diag(qml.matrix(H, wire_order=range(n))))
assert np.allclose(diag_p, probs_to_energies(Q, c, const, n, big_endian=True)), "PennyLane != QUBO"
print("PennyLane Hamiltonian: energies match, big-endian handled by probs_to_energies(big_endian=True)")

# XY mixer preserves the number of ones
M = xy_mixer_qiskit(n).to_matrix(sparse=True)
psi = dicke_state(n, inst.K)
assert np.allclose(M @ psi, (M @ psi) * (np.abs(psi) > 0)), "XY mixer leaks out of |x|=K"
Mp = qml.matrix(xy_mixer_pennylane(n), wire_order=range(n))
assert np.allclose(np.sort(np.linalg.eigvalsh(Mp)), np.sort(np.linalg.eigvalsh(M.toarray())))
print("XY mixer: keeps exactly K assets")

# Tiny XY-QAOA with CVaR, exact statevector, scipy optimiser
from scipy.linalg import expm  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

Md = M.toarray()
evals, evecs = np.linalg.eigh(Md)


def run(params, p=2):
    s = psi.copy()
    for l in range(p):
        s = np.exp(-1j * params[l] * diag_q) * s
        s = evecs @ (np.exp(-1j * params[p + l] * evals) * (evecs.conj().T @ s))
    return np.abs(s) ** 2


def obj(params):
    return cvar(diag_q, run(params), alpha=0.1)


best = min((minimize(obj, np.random.default_rng(s).uniform(0, 1, 4), method="COBYLA",
                     options={"maxiter": 300}) for s in range(5)), key=lambda r: r.fun)
pr = run(best.x)
top = int(np.argmax(pr))
x_opt = bruteforce(inst)["x"]
i_opt = int(sum(b << i for i, b in enumerate(x_opt)))
print(f"XY-QAOA p=2 + CVaR(0.1): P(optimum) = {pr[i_opt]:.3f} (uniform over |x|=K would be "
      f"{1 / np.count_nonzero(psi):.3f}); most likely bitstring = optimum: {top == i_opt}; "
      f"feasible: {inst.is_feasible(bits_to_x(top, n))}")
