"""PCE solver: Pauli Correlation Encoding, k = 3, noise-free numpy statevector.

    python run_sweep.py --solvers pce random_ls sa --sizes 50 100 --seeds 0 1 2 3 4

Returns the contract of pohack/core.py. `x_raw` is the circuit's own answer (top-K correlators,
cardinality exact, budget/sectors NOT guaranteed); `x` is x_raw after the common
repair + local search. Report both: random_ls shows how much the repair alone achieves.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

from ..encodings.pce import PCELoss, decode_sign, decode_topk
from ..repair import repair_and_polish


def pce(inst, seed=0, time_limit=None, k=3, layers=None, restarts=3, maxiter=300,
        lam_card=3.0, lam_budget=3.0, lam_sector=3.0, beta=0.5, polish=True):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    loss = PCELoss(inst, k=k, layers=layers, lam_card=lam_card, lam_budget=lam_budget,
                   lam_sector=lam_sector, beta=beta)
    best = None
    history = []
    for r in range(restarts):
        theta0 = rng.uniform(-np.pi, np.pi, loss.ansatz.n_params) * 0.5
        res = minimize(loss, theta0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
        ev = loss.correlators(res.x)
        x_try = decode_topk(ev, inst.K)
        f_try = inst.objective(x_try) if inst.is_feasible(x_try) else np.inf
        history.append(dict(loss=float(res.fun), nit=int(res.nit), feasible=bool(np.isfinite(f_try))))
        # pick the restart by its own decoded portfolio: feasible first, then objective, then loss
        key = (not np.isfinite(f_try), f_try, res.fun)
        if best is None or key < best[0]:
            best = (key, res, ev, x_try)
        if time_limit and time.perf_counter() - t0 > time_limit:
            break
    _, res, ev, x_raw = best
    x = repair_and_polish(inst, x_raw) if polish else x_raw
    xs = decode_sign(ev)
    return {
        "x": x,
        "x_raw": x_raw,
        "qubits": loss.nq,
        "encoding": f"PCE k={k}: asset i -> {loss.strings[0][0][0]}..-type {k}-body correlator, "
                    f"{loss.nq} qubits for n={inst.n}, readout top-K of <Pi_i>",
        "constraints": "card: quadratic penalty + exact top-K readout; budget: hinge penalty; "
                       "sector: hinge penalty; then classical repair + local search",
        "extra": dict(layers=loss.ansatz.layers, params=loss.ansatz.n_params, alpha=loss.alpha,
                      final_loss=float(res.fun), restarts=history,
                      sign_readout_card=int(xs.sum()), sign_readout_feasible=bool(inst.is_feasible(xs)),
                      raw_feasible=bool(inst.is_feasible(x_raw))),
    }
