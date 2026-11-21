"""Problem Hamiltonian built from a generator instance (shared by QAOA and, later, PCE).

Everything is expressed as a QUBO on x in {0,1}^n,

    H(x) = x^T Q x + c^T x + const,

then mapped to Ising form with x_i = (1 - Z_i) / 2.

Ingredients (all in NORMALISED units, see `scale`):
    objective   a (x^T B B^T x + d.x) - b mu.x        (official f, exact for binary x)
    cardinality lam_card * (sum x - K)^2               (off by default: XY mixer keeps K exactly)
    budget      (a) pairwise conflicts x_i x_j for pairs that can never fit (exact for K = 2)
                (b) unbalanced penalisation of h = 1 - p_hat.x >= 0, p_hat = price / budget:
                    -lam1 * h + lam2 * h^2              (Montanez-Barrera et al. 2022, no slack qubits)
    sector cap  same unbalanced penalisation per sector, only when the cap can actually bind (cap < K)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import Q as Q_RISK, coeffs


@dataclass
class QUBO:
    Q: np.ndarray          # (n, n) symmetric, diagonal holds nothing (linear terms go in c)
    c: np.ndarray          # (n,)
    const: float
    scale: float           # objective was divided by this

    def energy(self, X):
        """H for one bitstring (n,) or many (M, n)."""
        X = np.atleast_2d(X).astype(float)
        e = np.einsum("mi,ij,mj->m", X, self.Q, X) + X @ self.c + self.const
        return e if len(e) > 1 else float(e[0])

    def to_ising(self):
        """Return (h, J, offset) with H = sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j + offset."""
        n = len(self.c)
        Qs = (self.Q + self.Q.T) / 2
        np.fill_diagonal(Qs, 0.0)
        # x_i x_j = (1 - Z_i - Z_j + Z_i Z_j) / 4  ;  x_i = (1 - Z_i) / 2
        J = np.triu(Qs, 1) * 2 / 4                       # pair (i<j) appears twice in x^T Q x
        h = -self.c / 2 - Qs.sum(1) / 2
        offset = self.const + self.c.sum() / 2 + Qs.sum() / 4
        return h, J, offset


def objective_scale(inst, q=Q_RISK, n_samples=2000, seed=0):
    """Typical |change of f| for a single swap, used to normalise the Hamiltonian to O(1)."""
    rng = np.random.default_rng(seed)
    a, b = coeffs(inst, q)
    Sd = inst.B @ inst.B.T
    i = rng.integers(inst.n, size=n_samples)
    j = rng.integers(inst.n, size=n_samples)
    # change in the linear+diagonal part plus a typical cross term with a random K-subset
    x = np.zeros(inst.n)
    x[rng.choice(inst.n, inst.K, replace=False)] = 1
    g = Sd @ x
    df = a * (2 * (g[j] - g[i]) + inst.d[j] - inst.d[i]) - b * (inst.mu[j] - inst.mu[i])
    s = float(np.median(np.abs(df[i != j])))
    return s if s > 0 else 1.0


def _add_unbalanced(Q, c, const, w, rhs, lam1, lam2):
    """Add -lam1*h + lam2*h^2 with h = rhs - w.x to (Q, c, const) in place."""
    # h^2 = rhs^2 - 2 rhs w.x + (w.x)^2 ; (w.x)^2 = sum_ij w_i w_j x_i x_j, x_i^2 = x_i
    W = np.outer(w, w)
    Q += lam2 * (W - np.diag(np.diag(W)))
    c += lam2 * (np.diag(W) - 2 * rhs * w) + lam1 * w
    return const + lam2 * rhs**2 - lam1 * rhs


def build_qubo(inst, q=Q_RISK, lam_card=0.0, lam_budget=(1.0, 1.0), lam_sector=(1.0, 1.0),
               lam_pairs=None, scale=None):
    """QUBO of the full problem in normalised units. Penalty weights are in units of a
    typical swap move, so the same values work for every n.

    Budget options (can be combined):
      lam_budget=(l1, l2)  unbalanced penalisation (approximate; best grid value on tuning
                           seeds 100-139 was (1, 1): ground state = optimum in 71 % of cases)
      lam_pairs="auto"     pairwise conflict penalty, exact when K = 2
    """
    n = inst.n
    a, b = coeffs(inst, q)
    s = scale or objective_scale(inst, q)
    S = inst.B @ inst.B.T
    Q = a * (S - np.diag(np.diag(S))) / s
    c = (a * (np.diag(S) + inst.d) - b * inst.mu) / s
    const = 0.0

    if lam_card:
        # lam (sum x - K)^2 = lam [ sum_{i!=j} x_i x_j + (1 - 2K) sum x_i + K^2 ]
        Q += lam_card * (np.ones((n, n)) - np.eye(n))
        c += lam_card * (1 - 2 * inst.K)
        const += lam_card * inst.K**2

    if lam_pairs is not None:
        # Pairwise budget cuts: assets i, j can never be together if
        #   p_i + p_j + (cheapest K-2 other assets) > budget.
        # Valid for every K, and EXACT for K = 2 (the only K QAOA reaches: n = 10, 20).
        others = np.sort(inst.price)[: max(inst.K - 2, 0)].sum()
        conflict = (inst.price[:, None] + inst.price[None, :] + others) > inst.budget + 1e-9
        np.fill_diagonal(conflict, False)
        if lam_pairs == "auto":
            # larger than any objective gain a violating pair could bring
            spread = (c.max() - c.min()) * inst.K + (Q.max() - Q.min()) * inst.K**2
            lam_pairs = 1.0 + spread
        Q += lam_pairs * conflict / 2          # x^T Q x counts each pair twice

    if lam_budget:
        # budget is normalised to 1, and penalty measured in "fractions of the budget";
        # multiply by K so one asset's worth of overspend costs ~lam swap moves
        l1, l2 = lam_budget
        const = _add_unbalanced(Q, c, const, inst.price / inst.budget, 1.0, l1 * inst.K, l2 * inst.K**2)

    if lam_sector and inst.sector_cap < inst.K:
        l1, l2 = lam_sector
        for sct in range(inst.n_sectors):
            w = (inst.sector == sct).astype(float)
            if w.sum() > inst.sector_cap:
                const = _add_unbalanced(Q, c, const, w, float(inst.sector_cap), l1, l2)

    return QUBO(Q=Q, c=c, const=const, scale=s)
