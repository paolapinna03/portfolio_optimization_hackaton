"""PCE solver: Pauli Correlation Encoding, k = 3, noise-free numpy statevector.

    python run_sweep.py --solvers pce random_ls sa --sizes 50 100 --seeds 0 1 2 3 4

Returns the contract of pohack/core.py.
  x_raw  the circuit's own answer: correlators ranked, read out with decode_feasible
         (strongest first, skipping assets that would break budget / sector caps).
  x      x_raw after the common repair + local search.
Also in extra: the plain top-K readout (topk_gap-free, just feasibility) for comparison.

Tuning (n = 200, seed 0, see the thread notes): the circuit needs about 2 parameters per asset
(params ~ 2n) to reach the loss of the free relaxation; with params < n it stalls.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

from ..encodings.pce import PCELoss, decode_feasible, decode_sign, decode_topk, n_qubits_for
from ..repair import repair_and_polish


def default_layers(n, k=3, params_per_asset=2.0):
    nq = n_qubits_for(n, k)
    return max(2, int(round((params_per_asset * n - nq) / (2 * nq))))


def pce(inst, seed=0, time_limit=None, k=3, layers=None, restarts=2, maxiter=500,
        lam_card=3.0, lam_budget=3.0, lam_sector=3.0, beta=0.5, polish=True):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    loss = PCELoss(inst, k=k, layers=layers or default_layers(inst.n, k), lam_card=lam_card,
                   lam_budget=lam_budget, lam_sector=lam_sector, beta=beta)
    best = None
    history = []
    for r in range(restarts):
        theta0 = rng.uniform(-np.pi, np.pi, loss.ansatz.n_params) * 0.5
        res = minimize(loss, theta0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
        ev = loss.correlators(res.x)
        x_try = decode_feasible(ev, inst)
        f_try = inst.objective(x_try) if inst.is_feasible(x_try) else np.inf
        history.append(dict(loss=float(res.fun), nit=int(res.nit), feasible=bool(np.isfinite(f_try))))
        # choose the restart by the trained loss (the quantity the circuit optimises)
        key = (not np.isfinite(f_try), res.fun)
        if best is None or key < best[0]:
            best = (key, res, ev, x_try)
        if time_limit and time.perf_counter() - t0 > time_limit:
            break
    _, res, ev, x_raw = best
    x = repair_and_polish(inst, x_raw) if polish else x_raw
    xs, xk = decode_sign(ev), decode_topk(ev, inst.K)
    return {
        "x": x,
        "x_raw": x_raw,
        "qubits": loss.nq,
        "encoding": f"PCE k={k}: asset i -> {k}-body Pauli correlator (XXX/YYY/ZZZ on a qubit "
                    f"triple), {loss.nq} qubits for n={inst.n}",
        "constraints": "card: quadratic penalty + exact-K readout; budget: hinge penalty + "
                       "budget-aware readout; sector: hinge penalty + cap-aware readout; "
                       "then classical repair + local search",
        "extra": dict(layers=loss.ansatz.layers, params=loss.ansatz.n_params, alpha=loss.alpha,
                      final_loss=float(res.fun), restarts=history,
                      topk_feasible=bool(inst.is_feasible(xk)), topk_objective=float(inst.objective(xk)),
                      sign_readout_card=int(xs.sum()), raw_feasible=bool(inst.is_feasible(x_raw)),
                      wall_s=time.perf_counter() - t0),
    }
