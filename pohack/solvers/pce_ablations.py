"""Controls that show what the PCE circuit itself contributes.

Run them next to `pce` on the same instances:

    python run_sweep.py --solvers pce pce_free pce_random random_ls --sizes 50 100 200
    python summarize.py results/sweep.csv        # shows before-repair (raw) and after-repair

pce_free    SAME loss as pce (objective + penalties + regulariser), SAME readout, but the n
            values t_i = tanh(z_i) are free classical variables, optimised directly with
            L-BFGS. No circuit. If pce_free matches pce, the circuit is only a (compressed)
            parametrisation of a classical relaxation; the interesting result is then that
            ~2n circuit parameters on log-many qubits reach the same quality.
pce_random  The pce circuit with random, untrained parameters, same readout. Shows that
            training matters (the readout and repair alone do not do the work).
random_ls   (classical.py) random K-subset -> repair -> local search: what the repair alone
            achieves from a meaningless starting point.

All three return x_raw (before repair) and x (after the same repair + local search as pce),
so run_sweep records objective_raw / feasible_raw for every method.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

from ..encodings.pce import PCELoss, decode_feasible, decode_topk
from ..repair import repair_and_polish
from .pce import default_layers


def _result(inst, x_raw, ev, name, qubits, extra):
    xk = decode_topk(ev, inst.K)
    extra.update(raw_feasible=bool(inst.is_feasible(x_raw)), topk_feasible=bool(inst.is_feasible(xk)),
                 topk_objective=float(inst.objective(xk)))
    return {"x": repair_and_polish(inst, x_raw), "x_raw": x_raw, "qubits": qubits,
            "encoding": name,
            "constraints": "same loss penalties and readout as pce; then repair + local search",
            "extra": extra}


def pce_free(inst, seed=0, time_limit=None, restarts=2, maxiter=500, **loss_kw):
    """Same PCE loss, no circuit: optimise t = tanh(z) in (-1, 1)^n directly."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    loss = PCELoss(inst, layers=1, **loss_kw)   # layers irrelevant: only loss_t is used

    def f(z):
        t = np.tanh(z)
        L, dt = loss.loss_t(t)
        return L, dt * (1 - t * t)

    best = None
    history = []
    for r in range(restarts):
        # same spread of starting values as the circuit's typical initial correlators
        z0 = rng.normal(0.0, 0.5, inst.n)
        res = minimize(f, z0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
        history.append(dict(loss=float(res.fun), nit=int(res.nit)))
        if best is None or res.fun < best.fun:
            best = res
        if time_limit and time.perf_counter() - t0 > time_limit:
            break
    t = np.tanh(best.x)
    return _result(inst, decode_feasible(t, inst), t, "no circuit: same PCE loss on n free variables",
                   0, dict(final_loss=float(best.fun), restarts=history, variables=inst.n,
                           wall_s=time.perf_counter() - t0))


def pce_random(inst, seed=0, time_limit=None, layers=None, **loss_kw):
    """The pce circuit with random parameters, not trained."""
    rng = np.random.default_rng(seed)
    loss = PCELoss(inst, layers=layers or default_layers(inst.n), **loss_kw)
    theta = rng.uniform(-np.pi, np.pi, loss.ansatz.n_params) * 0.5   # same init as pce
    ev = loss.correlators(theta)
    return _result(inst, decode_feasible(ev, inst), ev,
                   f"PCE k=3 circuit, {loss.nq} qubits, random untrained parameters", loss.nq,
                   dict(final_loss=float(loss(theta, need_grad=False)), params=loss.ansatz.n_params))
