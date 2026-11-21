"""One-qubit-per-asset encoding: portfolio problem -> QUBO -> Ising Hamiltonian.

Qubit i <-> asset i. Convention: x_i = (1 - Z_i) / 2, so |0> = not selected, |1> = selected,
and the bitstring a simulator returns maps directly to x (bit i of the basis index = x_i).

    H(x) = f(x)                                   official objective (risk - return)
         + lam_card * (sum x - K)^2               optional: drop it when an XY mixer keeps K fixed
         + P(h_budget)                            unbalanced penalty, h = (budget - price.x)/p_med
         + sum_s P(h_s)                           unbalanced penalty, h_s = cap - (#selected in s)
    P(h) = -lam1 * h + lam2 * h^2                 (Montanez-Barrera et al., 2024): no slack qubits

Penalty weights are expressed in units of the typical one-swap objective change of each
instance ("swap scale"), so the same multipliers work from n = 10 to n = 1000 (the raw objective
shrinks ~50x over that range). Everything is divided by that scale, so coefficients are O(1).

Main entry points
    w = default_weights(inst)
    Q, c, const = build_qubo(inst, w)                 # f(x) ~ x^T Q x + c.x + const  (Q symmetric, zero diag)
    h, J, offset = qubo_to_ising(Q, c, const)         # H = sum h_i Z_i + sum_{i<j} J_ij Z_i Z_j + offset
    op = to_sparse_pauli_op(h, J, offset)             # Qiskit
    H = to_pennylane(h, J, offset)                    # PennyLane
    E = qubo_energies(Q, c, const, X)                 # energies of many bitstrings (rows of X)
    cvar(energies, probs, alpha=0.1)
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from ..core import Q as Q_RISK, coeffs


# ------------------------------------------------------------------ weights
def swap_scale(inst, q: float = Q_RISK, n_samples: int = 400, seed: int = 0) -> float:
    """Median |objective change| of a random one-in-one-out swap around a feasible portfolio."""
    from ..repair import repair
    a, b = coeffs(inst, q)
    x = repair(inst, np.zeros(inst.n, int), q)
    rng = np.random.default_rng(seed)
    sel, out = np.flatnonzero(x), np.flatnonzero(x == 0)
    y = inst.B.T @ x
    i = rng.choice(sel, n_samples)
    j = rng.choice(out, n_samples)
    Y2 = y[None, :] - inst.B[i] + inst.B[j]
    df = a * ((Y2 * Y2).sum(1) - y @ y + inst.d[j] - inst.d[i]) - b * (inst.mu[j] - inst.mu[i])
    return float(np.median(np.abs(df)))


@dataclass
class Weights:
    scale: float            # swap scale: every term below is divided by it
    lam_card: float         # cardinality penalty (multiples of scale); 0 -> off (XY mixer)
    lam1_budget: float      # unbalanced budget penalty, linear part
    lam2_budget: float      # unbalanced budget penalty, quadratic part
    lam1_sector: float
    lam2_sector: float
    lam_slack: float = 30.0  # budget penalty in "slack" mode
    q: float = Q_RISK

    def as_dict(self):
        return asdict(self)


def default_weights(inst, card: bool = True, mult: float = 3.0, q: float = Q_RISK) -> Weights:
    """Weights in units of the typical one-swap objective change ('swap scale').

    Grid search on n = 10, 20 (seeds 0-4, ground state vs brute force):
      unbalanced budget, lam1 = 3, lam2 = 1: ground state feasible 10/10, = optimum 7/10,
          optimum always among the lowest 27 states. A large lam2 also punishes *unused*
          budget and pushes the ground state away from the optimum.
      slack budget, lam = 30 (6 extra qubits): ground state = optimum 10/10.
    Cardinality: `mult` swaps per missing/extra asset (3 and 10 gave identical results).
    """
    lam = mult
    return Weights(scale=swap_scale(inst, q), lam_card=lam if card else 0.0,
                   lam1_budget=lam, lam2_budget=lam / 3, lam1_sector=lam, lam2_sector=lam / 3,
                   lam_slack=10 * lam, q=q)


# ------------------------------------------------------------------ QUBO
def _add_square(Q, c, const, u, c0, lam):
    """Add lam * (c0 - u.x)^2 to the QUBO (x binary, so x_i^2 = x_i)."""
    # c0^2 - 2 c0 u.x + (u.x)^2 ; the diagonal u_i^2 of outer(u, u) stays in Q here and is
    # moved into the linear part once, at the end of build_qubo (x_i^2 = x_i)
    Q += lam * np.outer(u, u)
    c -= lam * 2 * c0 * u
    return const + lam * c0 * c0


def _add_unbalanced(Q, c, const, u, c0, lam1, lam2):
    """Add -lam1*h + lam2*h^2 with h = c0 - u.x."""
    c += lam1 * u
    const -= lam1 * c0
    return _add_square(Q, c, const, u, c0, lam2)


def n_slack_qubits(inst, resolution: float) -> int:
    """Slack bits needed to write budget/p_med - price.x/p_med = s >= 0 with step `resolution`."""
    c0 = inst.budget / float(np.median(inst.price))
    return int(np.ceil(np.log2(c0 / resolution + 1)))


def build_qubo(inst, w: Weights | None = None, card: bool = True,
               budget_mode: str = "unbalanced", slack_resolution: float = 1 / 16):
    """Return (Q, c, const) with H(x) = x^T Q x + c.x + const, Q symmetric with zero diagonal.

    budget_mode
      "unbalanced"  -lam1*h + lam2*h^2, zero extra qubits. Ground state always feasible in
                    our tests, = optimum in 7/10 (the h^2 term also nudges how much budget
                    is left unused). See tests/test_ising.py.
      "slack"       lam_slack*(h - s)^2 with s = resolution * sum_k 2^k y_k on extra qubits
                    (n_slack_qubits). Exact up to lam2*resolution^2/4. Variables are
                    [x_0..x_{n-1}, y_0..y_{nb-1}]: the slack qubits come after the assets.

    Dense: meant for the one-qubit-per-asset encoding (n <= ~25). Energies are in units of
    w.scale, so H ~ number of 'typical swaps'.
    """
    w = w or default_weights(inst, card=card)
    n, K = inst.n, inst.K
    a, b = coeffs(inst, w.q)
    nb = n_slack_qubits(inst, slack_resolution) if budget_mode == "slack" else 0
    N = n + nb
    Q = np.zeros((N, N))
    c = np.zeros(N)
    # objective: a (x^T B B^T x + d.x) - b mu.x. The diagonal of a*BB^T is moved into the
    # linear part at the end (x_i^2 = x_i), together with the penalties' diagonals.
    Q[:n, :n] = a * (inst.B @ inst.B.T)
    c[:n] = a * inst.d - b * inst.mu
    const = 0.0

    def pad(u):
        v = np.zeros(N)
        v[:len(u)] = u
        return v

    if card and w.lam_card:
        const = _add_square(Q, c, const, pad(np.ones(n)), K, w.lam_card * w.scale)
    p_med = float(np.median(inst.price))
    u_b, c0_b = inst.price / p_med, inst.budget / p_med
    if budget_mode == "slack":
        u = np.concatenate([u_b, slack_resolution * 2.0 ** np.arange(nb)])
        const = _add_square(Q, c, const, u, c0_b, w.lam_slack * w.scale)
    elif budget_mode == "unbalanced":
        const = _add_unbalanced(Q, c, const, pad(u_b), c0_b,
                                w.lam1_budget * w.scale, w.lam2_budget * w.scale)
    else:
        raise ValueError(budget_mode)
    for s in range(inst.n_sectors):
        mask = (inst.sector == s).astype(float)
        # the cap can only bind if the sector has more assets than the cap and cap < K
        if mask.sum() > inst.sector_cap and inst.sector_cap < K:
            const = _add_unbalanced(Q, c, const, pad(mask), inst.sector_cap,
                                    w.lam1_sector * w.scale, w.lam2_sector * w.scale)
    # move the diagonal (x_i^2 = x_i) into the linear part
    c = c + np.diag(Q).copy()
    np.fill_diagonal(Q, 0.0)
    return Q / w.scale, c / w.scale, const / w.scale


def from_hamiltonian(qubo):
    """Use Paola's pohack.hamiltonian.QUBO with every helper here (same convention:
    Q symmetric with zero diagonal, linear terms in c). E.g.
        Q, c, const = from_hamiltonian(pohack.hamiltonian.build_qubo(inst, lam_pairs="auto"))
        op = to_sparse_pauli_op(*qubo_to_ising(Q, c, const))
    """
    Q = (qubo.Q + qubo.Q.T) / 2
    np.fill_diagonal(Q, 0.0)
    return Q, np.asarray(qubo.c, float), float(qubo.const)


def qubo_energies(Q, c, const, X):
    """Energies of the rows of X (0/1 matrix, shape (batch, n))."""
    X = np.asarray(X, float)
    return np.einsum("bi,ij,bj->b", X, Q, X) + X @ c + const


def all_bitstrings(n):
    """All 2^n bitstrings as rows, row index = basis-state index (bit i = qubit i)."""
    idx = np.arange(2 ** n)
    return ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int8)


# ------------------------------------------------------------------ Ising
def qubo_to_ising(Q, c, const):
    """x_i = (1 - z_i)/2. Returns h (n,), J (n, n upper-triangular), offset with
    H = sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j + offset."""
    Qu = np.triu(Q, 1) + np.tril(Q, -1).T          # pair weights for i < j (Q symmetric -> 2 Q_ij)
    J = Qu / 4.0
    h = -c / 2.0 - (Qu.sum(1) + Qu.sum(0)) / 4.0
    offset = const + c.sum() / 2.0 + Qu.sum() / 4.0
    return h, J, offset


def ising_energies(h, J, offset, Z):
    """Energies for spin configurations (rows of Z in {+1,-1})."""
    Z = np.asarray(Z, float)
    return Z @ h + np.einsum("bi,ij,bj->b", Z, J, Z) + offset


# ------------------------------------------------------------------ adapters
def to_sparse_pauli_op(h, J, offset=0.0, tol=1e-12):
    """Qiskit SparsePauliOp. Qiskit labels are little-endian: qubit 0 is the rightmost char."""
    from qiskit.quantum_info import SparsePauliOp
    n = len(h)
    terms = []
    for i in range(n):
        if abs(h[i]) > tol:
            terms.append(("Z", [i], h[i]))
    ii, jj = np.nonzero(np.abs(J) > tol)
    for i, j in zip(ii, jj):
        terms.append(("ZZ", [i, j], J[i, j]))
    if abs(offset) > tol:
        terms.append(("", [], offset))
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n).simplify()


def to_pennylane(h, J, offset=0.0, tol=1e-12):
    """PennyLane Hamiltonian on wires 0..n-1 (wire i = asset i)."""
    import pennylane as qml
    coeffs_, ops = [], []
    for i in range(len(h)):
        if abs(h[i]) > tol:
            coeffs_.append(float(h[i])); ops.append(qml.PauliZ(i))
    ii, jj = np.nonzero(np.abs(J) > tol)
    for i, j in zip(ii, jj):
        coeffs_.append(float(J[i, j])); ops.append(qml.PauliZ(int(i)) @ qml.PauliZ(int(j)))
    if abs(offset) > tol:
        coeffs_.append(float(offset)); ops.append(qml.Identity(0))
    return qml.Hamiltonian(coeffs_, ops)


def xy_mixer_pairs(n, ring: bool = True):
    """Qubit pairs for the XY mixer sum (X_i X_j + Y_i Y_j)/2: it swaps |01> <-> |10>, so the
    number of selected assets never changes (Hodson 2019, Wang 2020). Ring = nearest neighbours;
    use all pairs (complete graph) for faster mixing on small n."""
    pairs = [(i, i + 1) for i in range(n - 1)]
    if ring and n > 2:
        pairs.append((n - 1, 0))
    return pairs


def xy_mixer_qiskit(n, pairs=None):
    from qiskit.quantum_info import SparsePauliOp
    pairs = pairs or xy_mixer_pairs(n)
    terms = [(p, [i, j], 0.5) for i, j in pairs for p in ("XX", "YY")]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n)


def xy_mixer_pennylane(n, pairs=None):
    import pennylane as qml
    pairs = pairs or xy_mixer_pairs(n)
    ops, cs = [], []
    for i, j in pairs:
        ops += [qml.PauliX(i) @ qml.PauliX(j), qml.PauliY(i) @ qml.PauliY(j)]
        cs += [0.5, 0.5]
    return qml.Hamiltonian(cs, ops)


def dicke_state(n, K):
    """Statevector of the Dicke state |D^n_K>: equal superposition of all bitstrings with
    exactly K ones. Start the XY-mixer QAOA here (qml.StatePrep / Qiskit initialize; for a
    circuit-level preparation see Baertschi & Eidenbenz 2019)."""
    idx = np.arange(2 ** n)
    pc = np.array([bin(i).count("1") for i in idx])
    psi = (pc == K).astype(complex)
    return psi / np.linalg.norm(psi)


# ------------------------------------------------------------------ CVaR
def cvar(energies, probs=None, alpha: float = 0.1) -> float:
    """CVaR_alpha (Barkoutsos et al., 2020): mean energy of the best alpha fraction of the
    distribution. alpha = 1 is the usual expectation value. `energies` per bitstring (or per
    shot); `probs` their probabilities (None = equal weights, e.g. a list of shots)."""
    e = np.asarray(energies, float)
    p = np.full(len(e), 1.0 / len(e)) if probs is None else np.asarray(probs, float)
    order = np.argsort(e)
    e, p = e[order], p[order]
    cum = np.cumsum(p)
    take = np.minimum(p, np.maximum(alpha - (cum - p), 0.0))
    return float((take * e).sum() / alpha)


def bits_to_x(index: int, n: int, big_endian: bool = False) -> np.ndarray:
    """Basis-state index -> portfolio x.

    Qiskit (Statevector.probabilities, sampler counts read as int) is little-endian: bit i of
    the index = qubit i -> use big_endian=False. PennyLane qml.probs is big-endian (wire 0 is
    the most significant bit) -> use big_endian=True.
    """
    x = np.array([(index >> i) & 1 for i in range(n)], dtype=int)
    return x[::-1] if big_endian else x


def probs_to_energies(Q, c, const, n, big_endian: bool = False):
    """Energy of every basis state in the order a simulator's probability vector uses, so that
    cvar(probs_to_energies(...), probs) works directly on qml.probs / Statevector.probabilities."""
    X = all_bitstrings(n)
    if big_endian:
        X = X[:, ::-1]
    return qubo_energies(Q, c, const, X)
