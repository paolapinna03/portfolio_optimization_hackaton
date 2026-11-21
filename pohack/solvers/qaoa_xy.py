"""QAOA with an XY mixer on a Dicke state (PennyLane), connected to the real instances.

Built on Carlos's structure (Carlos/qaoa.py: cost layer + mixer layer, COBYLA), with the
changes agreed in the plan:

    encoding      one qubit per asset (x_i = 1 <-> qubit i measured in |1>)
    initial state Dicke state |D(n, K)>: equal superposition of all portfolios with K assets
    mixer         XY ring (parity-ordered), conserves Hamming weight -> cardinality exact
    cost          normalised objective + budget: pairwise conflicts x_i x_j (exact for K = 2,
                  i.e. every n <= 20 in the sweep; unbalanced penalisation added for K > 2)
                  + sector cap (same, only when cap < K; never binds at n <= 20)
    loss          CVaR_alpha of the cost over exact statevector probabilities
    init          linear ramp (annealing-like), then layer-by-layer warm start p -> p+1
    readout       best bitstring among the most probable ones -> repair -> <= 10 swaps

Only practical for n <= ~20 (2^n amplitudes).
"""
from __future__ import annotations

import itertools
import math
import time

import numpy as np
import pennylane as qml
from scipy.optimize import minimize

from ..hamiltonian import build_qubo
from ..repair import local_search, repair


DIAGONAL_MAX_QUBITS = 16   # above this, the cost layer is applied gate by gate (see build_qaoa)


def _weight_k_states(n, K):
    """All bitstrings with K ones: (M, n) array and their PennyLane basis indices (wire 0 = MSB)."""
    combos = list(itertools.combinations(range(n), K))
    X = np.zeros((len(combos), n), dtype=np.int8)
    for r, cmb in enumerate(combos):
        X[r, list(cmb)] = 1
    idx = X @ (1 << np.arange(n - 1, -1, -1))
    return X, idx


def _ring_edges(n):
    even = [(i, i + 1) for i in range(0, n - 1, 2)]
    odd = [(i, i + 1) for i in range(1, n - 1, 2)]
    close = [(n - 1, 0)] if n > 2 else []
    return even + odd + close


def ising_diagonal(h, J):
    """Diagonal of sum h_i Z_i + sum_{i<j} J_ij Z_i Z_j over all 2^n basis states (wire 0 = MSB)."""
    n = len(h)
    states = np.arange(2**n)
    Z = 1.0 - 2.0 * ((states[:, None] >> np.arange(n - 1, -1, -1)[None, :]) & 1)
    return Z @ h + np.einsum("si,ij,sj->s", Z, np.triu(J, 1), Z)


def build_qaoa(n, h, J, dicke_state, p):
    dev = qml.device("lightning.qubit", wires=n)
    edges = _ring_edges(n)
    diag = ising_diagonal(h, J)

    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if abs(J[i, j]) > 1e-12]

    def cost_layer(gamma):
        # exp(-i gamma H_C) for diagonal H_C = sum h_i Z_i + sum J_ij Z_i Z_j.
        if n <= DIAGONAL_MAX_QUBITS:
            # ONE diagonal unitary: identical to the RZ + IsingZZ gate sequence, ~100x faster
            qml.DiagonalQubitUnitary(np.exp(-1j * gamma * diag), wires=range(n))
        else:
            # PennyLane 0.45 builds a dense 2^n x 2^n matrix for DiagonalQubitUnitary at
            # n = 20 (MemoryError, 16 TiB), so use the equivalent gate sequence there.
            for i in range(n):
                qml.RZ(2 * gamma * h[i], wires=i)
            for i, j in pairs:
                qml.IsingZZ(2 * gamma * J[i, j], wires=[i, j])

    def mixer_layer(beta):
        # exp(-i beta (XX + YY)/2) on each ring edge; XX and YY commute on the same pair
        for i, j in edges:
            qml.IsingXX(beta, wires=[i, j])
            qml.IsingYY(beta, wires=[i, j])

    @qml.qnode(dev)
    def probs(params):
        gammas, betas = params[:p], params[p:]
        qml.StatePrep(dicke_state, wires=range(n))
        for k in range(p):
            cost_layer(gammas[k])
            mixer_layer(betas[k])
        return qml.probs(wires=range(n))

    return probs


def _cvar(probs, energies_sorted, order, alpha):
    """CVaR_alpha: mean energy of the best alpha fraction of probability mass."""
    pk = probs[order]
    cum = np.cumsum(pk)
    take = np.minimum(pk, np.maximum(alpha - (cum - pk), 0.0))
    return float(take @ energies_sorted / alpha)


def solve(inst, seed=0, time_limit=None, p=3, alpha=0.2, maxiter=200, ls_swaps=10,
          lam_sector=(1.0, 1.0), top_m=10):
    n, K = inst.n, inst.K
    if n > 22:
        raise ValueError(f"QAOA one-qubit-per-asset needs {n} qubits; limited to n <= 22")
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # budget: pairwise conflicts (exact for K = 2, which is every n <= 20 in the official sweep);
    # for K > 2 add the unbalanced penalisation on top (approximate)
    lam_budget = None if K == 2 else (1.0, 1.0)
    qubo = build_qubo(inst, lam_card=0.0, lam_budget=lam_budget, lam_sector=lam_sector,
                      lam_pairs="auto")
    h, J, _ = qubo.to_ising()
    X, idx = _weight_k_states(n, K)
    E = qubo.energy(X)                       # Hamiltonian value of every weight-K bitstring
    order_local = np.argsort(E)
    order = idx[order_local]
    E_sorted = E[order_local]

    dicke = np.zeros(2**n)
    dicke[idx] = 1 / math.sqrt(len(idx))

    # layer-by-layer: p = 1, 2, ..., p_max, each warm-started from the previous one
    gammas, betas = np.array([0.4]), np.array([0.4])
    n_evals, history = 0, []
    for layer in range(1, p + 1):
        if layer > 1:   # interpolate the previous schedule onto `layer` points (INTERP)
            xs_old, xs_new = np.linspace(0, 1, layer - 1), np.linspace(0, 1, layer)
            gammas = np.interp(xs_new, xs_old, gammas) if layer > 2 else np.array([gammas[0]] * 2)
            betas = np.interp(xs_new, xs_old, betas) if layer > 2 else np.array([betas[0]] * 2)
            # nudge towards a linear ramp: gamma up, beta down
            ramp = np.linspace(0.5, 1.5, layer)
            gammas, betas = gammas * ramp, betas * ramp[::-1]
        circuit = build_qaoa(n, h, J, dicke, layer)

        def loss(params):
            return _cvar(np.asarray(circuit(params)), E_sorted, order, alpha)

        res = minimize(loss, np.concatenate([gammas, betas]) + 0.01 * rng.standard_normal(2 * layer),
                       method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.2})
        gammas, betas = res.x[:layer], res.x[layer:]
        n_evals += res.nfev
        history.append(float(res.fun))
        if time_limit and time.perf_counter() - t0 > time_limit:
            p = layer
            break

    probs = np.asarray(circuit(np.concatenate([gammas, betas])))
    pk = probs[idx]
    # readout: among the top_m most probable portfolios, the one with the best true objective
    # that is feasible; if none is feasible, the one with the lowest Hamiltonian energy
    top = np.argsort(-pk)[:top_m]
    feas = [r for r in top if inst.is_feasible(X[r])]
    if feas:
        r_best = min(feas, key=lambda r: inst.objective(X[r]))
    else:
        r_best = top[np.argmin(E[top])]
    x_raw = X[r_best].astype(int)
    x = local_search(inst, repair(inst, x_raw), max_iter=ls_swaps)

    # diagnostics: how much probability sits on the best feasible portfolio
    obj = np.array([inst.objective(xr) if inst.is_feasible(xr) else np.inf for xr in X])
    r_opt = int(np.argmin(obj))
    feas_mask = np.isfinite(obj)
    return {
        "x": x,
        "x_raw": x_raw,
        "qubits": n,
        "encoding": "one-qubit-per-asset",
        "constraints": ("card: Dicke state + XY ring mixer (exact); "
                        + ("budget: pairwise conflict penalty (exact for K=2) + repair; " if K == 2 else
                           "budget: pairwise cuts + unbalanced penalisation + repair; ")
                        + ("sector: unbalanced penalisation + repair" if inst.sector_cap < K
                           else "sector: cap >= K, cannot bind (omitted)")),
        "extra": {
            "p": p, "alpha": alpha, "evals": int(n_evals), "cvar_by_layer": history,
            "p_optimal": float(pk[r_opt]),
            "p_uniform": 1.0 / len(idx),
            "p_feasible": float(pk[feas_mask].sum()),
            "subspace_dim": int(len(idx)),
            "wall_s": time.perf_counter() - t0,
        },
    }
