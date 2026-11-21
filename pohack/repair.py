"""Classical repair and local search, shared by every solver.

repair(inst, x)       -> feasible x close to the input (or best effort, see below)
local_search(inst, x) -> feasible x improved by best-improvement swaps

Both keep cardinality exact. The final word on feasibility is inst.is_feasible.
"""
from __future__ import annotations

import time

import numpy as np

from .core import Q, coeffs, swap_delta_matrix, swap_feasible_mask


def _add_delta(inst, x, q=Q):
    """f(x + e_j) - f(x) for every j (meaningful only for j not in x)."""
    a, b = coeffs(inst, q)
    y = inst.B.T @ x
    return a * (2 * inst.B @ y + (inst.B * inst.B).sum(1) + inst.d) - b * inst.mu


def _remove_delta(inst, x, q=Q):
    """f(x - e_i) - f(x) for every i (meaningful only for i in x)."""
    a, b = coeffs(inst, q)
    y = inst.B.T @ x
    return a * (-2 * inst.B @ y + (inst.B * inst.B).sum(1) - inst.d) + b * inst.mu


def repair(inst, x, q: float = Q) -> np.ndarray:
    """Turn any 0/1 vector into a feasible portfolio, changing as little as possible.

    1. Sector caps: drop the worst assets of over-full sectors.
    2. Cardinality: drop worst / add best (respecting caps and leaving budget room).
    3. Budget: cheapest-cost swaps (best objective change per unit of price saved).
    """
    x = np.asarray(x, dtype=np.int64).copy()
    K, cap = inst.K, inst.sector_cap
    price, sector = inst.price, inst.sector

    # 1) sector caps
    for s in range(inst.n_sectors):
        while True:
            idx = np.flatnonzero((x == 1) & (sector == s))
            if len(idx) <= cap:
                break
            x[idx[np.argmin(_remove_delta(inst, x, q)[idx])]] = 0

    # 2a) too many assets: remove the one whose removal helps most
    while x.sum() > K:
        idx = np.flatnonzero(x)
        x[idx[np.argmin(_remove_delta(inst, x, q)[idx])]] = 0

    # 2b) too few: add the best asset that keeps caps and leaves room for the rest
    while x.sum() < K:
        need_after = K - x.sum() - 1
        counts = np.bincount(sector[x == 1], minlength=inst.n_sectors)
        cand = np.flatnonzero((x == 0) & (counts[sector] < cap))
        cheapest = np.sort(price[x == 0])
        room = inst.budget - price @ x - cheapest[:need_after].sum()
        ok = cand[price[cand] <= room + 1e-9]
        if len(ok) == 0:                       # budget cannot be kept: ignore it here, step 3 fixes it
            ok = cand
        x[ok[np.argmin(_add_delta(inst, x, q)[ok])]] = 1

    # 3) budget: swap expensive assets for cheaper ones
    for _ in range(10 * K):
        over = price @ x - inst.budget
        if over <= 1e-9:
            break
        sel, out, D = swap_delta_matrix(inst, x, q)
        saving = price[sel][:, None] - price[out][None, :]
        counts = np.bincount(sector[sel], minlength=inst.n_sectors)
        s_in, s_out = sector[sel][:, None], sector[out][None, :]
        ok = (saving > 0) & ((s_in == s_out) | (counts[s_out] < cap))
        if not ok.any():
            break
        # prefer swaps that close the gap; among them best objective per unit saved
        score = np.where(ok, D / np.minimum(saving, over), np.inf)
        a_, b_ = np.unravel_index(np.argmin(score), score.shape)
        x[sel[a_]], x[out[b_]] = 0, 1
    return x


def local_search(inst, x, q: float = Q, time_limit: float | None = None, max_iter: int = 100_000):
    """Best-improvement swap local search inside the feasible region."""
    x = np.asarray(x, dtype=np.int64).copy()
    if not inst.is_feasible(x):
        x = repair(inst, x, q)
    t0 = time.perf_counter()
    for it in range(max_iter):
        sel, out, D = swap_delta_matrix(inst, x, q)
        D = np.where(swap_feasible_mask(inst, x, sel, out), D, np.inf)
        a_, b_ = np.unravel_index(np.argmin(D), D.shape)
        if D[a_, b_] >= -1e-12:
            break
        x[sel[a_]], x[out[b_]] = 0, 1
        if time_limit and time.perf_counter() - t0 > time_limit:
            break
    return x


def repair_and_polish(inst, x, q: float = Q, time_limit: float | None = None):
    """Convenience: repair, then local search. Use this as the common post-processing."""
    return local_search(inst, repair(inst, x, q), q, time_limit)
