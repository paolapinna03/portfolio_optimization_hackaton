"""Common solver interface and fast objective helpers.

Every solver is a function

    solve(inst, seed=0, time_limit=None, **kwargs) -> dict

that returns at least {"x": 0/1 array of length n}. Optional keys:

    "x_raw"       portfolio before classical repair (lets us report raw feasibility)
    "qubits"      number of qubits used (0 for classical solvers)
    "encoding"    e.g. "one-qubit-per-asset", "PCE k=2"
    "constraints" how each constraint is enforced, e.g. "card: XY mixer; budget: penalty+repair"
    "extra"       dict with anything else (bound, iterations, circuit depth, ...)

The runner times the call and scores it ONLY with inst.objective / inst.is_feasible.
"""
from __future__ import annotations

import numpy as np

Q = 0.5  # official risk-aversion parameter


def coeffs(inst, q: float = Q):
    """Scale factors so that f(x) = a * (|B^T x|^2 + d.x) - b * mu.x for binary x."""
    return q / inst.K**2, (1 - q) / inst.K


def fast_objective(inst, x, q: float = Q) -> float:
    """Same value as inst.objective(x, q) for binary x (uses x_i^2 = x_i)."""
    a, b = coeffs(inst, q)
    y = inst.B.T @ x
    return float(a * (y @ y + inst.d @ x) - b * inst.mu @ x)


def swap_delta_matrix(inst, x, q: float = Q):
    """Objective change for every swap (remove i in S, add j not in S).

    Returns (sel, out, D) with D[a, b] = f(x - e_sel[a] + e_out[b]) - f(x).
    Cost O(K * n * m) using the factor form, never builds Sigma.
    """
    a, b = coeffs(inst, q)
    sel = np.flatnonzero(x)
    out = np.flatnonzero(x == 0)
    B = inst.B
    y = B.T @ x                                 # (m,)
    Ys = y[None, :] - B[sel]                    # y after removing i, (K, m)
    # |y - B_i + B_j|^2 - |y|^2 = |Ys_i|^2 - |y|^2 + 2 Ys_i.B_j + |B_j|^2
    base = (Ys * Ys).sum(1) - y @ y - inst.d[sel] + b * inst.mu[sel] / a
    Bo = B[out]
    D = 2.0 * Ys @ Bo.T + ((Bo * Bo).sum(1) + inst.d[out] - b * inst.mu[out] / a)[None, :]
    D += base[:, None]
    return sel, out, a * D


def swap_feasible_mask(inst, x, sel, out):
    """Boolean (K, n-K) mask of swaps that keep budget and sector caps satisfied
    (assuming x itself satisfies them)."""
    slack = inst.budget - float(inst.price @ x)
    ok_budget = (inst.price[out][None, :] - inst.price[sel][:, None]) <= slack + 1e-9
    counts = np.bincount(inst.sector[sel], minlength=inst.n_sectors)
    s_in, s_out = inst.sector[sel][:, None], inst.sector[out][None, :]
    ok_sector = (s_in == s_out) | (counts[s_out] < inst.sector_cap)
    return ok_budget & ok_sector
