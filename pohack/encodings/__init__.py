"""Encodings of the portfolio problem for quantum solvers.

ising.py  one qubit per asset: QUBO -> Ising coefficients (h, J, const), adapters for
          Qiskit (SparsePauliOp) and PennyLane, XY mixer, Dicke state, CVaR. For QAOA/VQE.
pce.py    Pauli Correlation Encoding (k-body correlators on few qubits) with a small
          numpy statevector simulator and adjoint gradients. For n = 50 ... 10000.
"""
