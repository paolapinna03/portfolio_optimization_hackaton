"""Classical solvers: the benchmark the quantum solvers are judged against."""
from __future__ import annotations

import itertools
import math
import time

import numpy as np

from ..core import Q, coeffs, fast_objective
from ..repair import local_search, repair


def _classical(x, **extra):
    return {"x": x, "qubits": 0, "encoding": "classical", "constraints": "exact (feasible moves only)",
            "extra": extra}


# ---------------------------------------------------------------- brute force
def bruteforce(inst, seed=0, time_limit=None, q=Q, max_combos=3_000_000):
    """Exact optimum by enumeration of all C(n, K) subsets. Only for tiny n."""
    n, K = inst.n, inst.K
    total = math.comb(n, K)
    if total > max_combos:
        raise ValueError(f"C({n},{K}) = {total:.3g} subsets, too many for brute force")
    a, b = coeffs(inst, q)
    best_f, best = np.inf, None
    it = itertools.combinations(range(n), K)
    while True:
        chunk = np.array(list(itertools.islice(it, 200_000)))
        if chunk.size == 0:
            break
        X = np.zeros((len(chunk), n))
        X[np.arange(len(chunk))[:, None], chunk] = 1
        Y = X @ inst.B
        f = a * ((Y * Y).sum(1) + X @ inst.d) - b * X @ inst.mu
        feas = (X @ inst.price <= inst.budget + 1e-9)
        for s in range(inst.n_sectors):
            feas &= X[:, inst.sector == s].sum(1) <= inst.sector_cap
        f[~feas] = np.inf
        i = int(np.argmin(f))
        if f[i] < best_f:
            best_f, best = f[i], X[i].astype(int)
    return _classical(best, n_subsets=total, optimal=True)


# ---------------------------------------------------------------- greedy + LS
def greedy_ls(inst, seed=0, time_limit=None, q=Q):
    """Greedy construction (repair of the empty portfolio) followed by swap local search."""
    x = local_search(inst, repair(inst, np.zeros(inst.n, int), q), q, time_limit)
    return _classical(x)


def random_ls(inst, seed=0, time_limit=None, q=Q):
    """Random K-subset -> repair -> local search. Ablation baseline for 'quantum + repair'."""
    rng = np.random.default_rng(seed)
    x = np.zeros(inst.n, int)
    x[rng.choice(inst.n, inst.K, replace=False)] = 1
    out = _classical(local_search(inst, repair(inst, x, q), q, time_limit))
    out["x_raw"] = x
    return out


# ---------------------------------------------------------------- simulated annealing
def simulated_annealing(inst, seed=0, time_limit=None, q=Q, n_steps=None, restarts=4):
    """Swap-move simulated annealing over feasible portfolios.

    Each move swaps one selected asset for an unselected one; only moves that keep budget
    and sector caps are proposed, so the chain never leaves the feasible region.
    The objective change is computed in O(m) with the factor form.
    """
    rng = np.random.default_rng(seed)
    n, K = inst.n, inst.K
    a, b = coeffs(inst, q)
    B, d, mu, price, sector = inst.B, inst.d, inst.mu, inst.price, inst.sector
    cap, budget = inst.sector_cap, inst.budget
    n_steps = n_steps or int(min(2_000_000, 20_000 + 400 * n))
    t_start = time.perf_counter()
    per_restart = (time_limit / restarts) if time_limit else None

    best_x, best_f = None, np.inf
    for r in range(restarts):
        if r == 0:
            x = repair(inst, np.zeros(n, int), q)
        else:
            x0 = np.zeros(n, int)
            x0[rng.choice(n, K, replace=False)] = 1
            x = repair(inst, x0, q)
        sel = list(np.flatnonzero(x))
        out = list(np.flatnonzero(x == 0))
        y = B.T @ x
        cost = float(price @ x)
        counts = np.bincount(sector[x == 1], minlength=inst.n_sectors)
        f = fast_objective(inst, x, q)
        cur_best_f, cur_best = f, x.copy()

        # temperature from the spread of random feasible moves
        samp = []
        for _ in range(200):
            i, j = sel[rng.integers(K)], out[rng.integers(n - K)]
            y2 = y - B[i] + B[j]
            samp.append(abs(a * (y2 @ y2 - y @ y + d[j] - d[i]) - b * (mu[j] - mu[i])))
        T0 = float(np.median(samp)) or 1e-6
        T1 = T0 * 1e-4
        steps = n_steps // restarts
        I = rng.integers(K, size=steps)
        J = rng.integers(n - K, size=steps)
        U = np.log(rng.random(steps))
        t0 = time.perf_counter()
        for s in range(steps):
            ii, jj = I[s], J[s]
            i, j = sel[ii], out[jj]
            if cost - price[i] + price[j] > budget + 1e-9:
                continue
            if sector[i] != sector[j] and counts[sector[j]] >= cap:
                continue
            y2 = y - B[i] + B[j]
            df = a * (y2 @ y2 - y @ y + d[j] - d[i]) - b * (mu[j] - mu[i])
            T = T0 * (T1 / T0) ** (s / steps)
            if df <= 0 or U[s] < -df / T:
                y, f = y2, f + df
                cost += price[j] - price[i]
                counts[sector[i]] -= 1
                counts[sector[j]] += 1
                sel[ii], out[jj] = j, i
                if f < cur_best_f - 1e-15:
                    cur_best_f = f
                    cur_best = np.zeros(n, int)
                    cur_best[sel] = 1
            if per_restart and (s & 1023) == 0 and time.perf_counter() - t0 > per_restart:
                break
        cur_best = local_search(inst, cur_best, q)
        fb = fast_objective(inst, cur_best, q)
        if fb < best_f:
            best_f, best_x = fb, cur_best
    return _classical(best_x, restarts=restarts, steps=n_steps,
                      wall=time.perf_counter() - t_start)


# ---------------------------------------------------------------- exact MIQP (SCIP, open source)
def miqp_scip(inst, seed=0, time_limit=60.0, q=Q, warm_start=True):
    """Same factor-form MIQP as miqp_gurobi, solved with the open-source SCIP (no size limit).

    SCIP needs a linear objective, so the risk goes into an epigraph constraint t >= y.y.
    """
    from pyscipopt import Model, quicksum

    n, m = inst.B.shape
    a, b = coeffs(inst, q)
    mdl = Model("portfolio")
    mdl.hideOutput()
    mdl.setParam("limits/time", float(time_limit or 60.0))
    mdl.setParam("randomization/randomseedshift", int(seed))
    mdl.setParam("limits/gap", 1e-6)
    x = [mdl.addVar(vtype="B", name=f"x{i}") for i in range(n)]
    y = [mdl.addVar(lb=None, name=f"y{k}") for k in range(m)]
    t = mdl.addVar(lb=0.0, name="t")
    for k in range(m):
        mdl.addCons(y[k] == quicksum(float(inst.B[i, k]) * x[i] for i in range(n)))
    mdl.addCons(t >= quicksum(y[k] * y[k] for k in range(m)))
    mdl.addCons(quicksum(x) == inst.K)
    mdl.addCons(quicksum(float(inst.price[i]) * x[i] for i in range(n)) <= inst.budget)
    for s in range(inst.n_sectors):
        idx = np.flatnonzero(inst.sector == s)
        if len(idx) > inst.sector_cap:
            mdl.addCons(quicksum(x[i] for i in idx) <= inst.sector_cap)
    lin = a * inst.d - b * inst.mu
    mdl.setObjective(a * t + quicksum(float(lin[i]) * x[i] for i in range(n)), "minimize")
    if warm_start:
        xs = simulated_annealing(inst, seed, time_limit=min(5.0, 0.1 * (time_limit or 60)),
                                 restarts=1)["x"]
        sol = mdl.createSol()
        yv = inst.B.T @ xs
        for i in range(n):
            mdl.setSolVal(sol, x[i], float(xs[i]))
        for k in range(m):
            mdl.setSolVal(sol, y[k], float(yv[k]))
        mdl.setSolVal(sol, t, float(yv @ yv))
        mdl.addSol(sol, free=True)
    mdl.optimize()
    if mdl.getNSols() == 0:
        raise RuntimeError(f"SCIP found no solution (status {mdl.getStatus()})")
    best = mdl.getBestSol()
    xs = np.array([best[v] > 0.5 for v in x], dtype=int)
    return _classical(xs, optimal=mdl.getStatus() == "optimal", bound=float(mdl.getDualbound()),
                      mip_gap=float(mdl.getGap()), status=mdl.getStatus(), nodes=float(mdl.getNNodes()))


# ---------------------------------------------------------------- exact MIQP (Gurobi)
def miqp_gurobi(inst, seed=0, time_limit=60.0, q=Q, warm_start=True, threads=0):
    """Exact mixed-integer QP with Gurobi, written in factor form.

    min a (y.y + d.x) - b mu.x   s.t.  y = B^T x,  sum x = K,  price.x <= budget,
                                       sum_{i in s} x_i <= cap,  x binary
    The quadratic part has only m (= 1 + sectors + 3) continuous variables, which keeps the
    relaxation tight and fast. Reports the proven lower bound so we can quote optimality gaps.
    """
    import gurobipy as gp
    from gurobipy import GRB

    n, m = inst.B.shape
    a, b = coeffs(inst, q)
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    mdl = gp.Model("portfolio", env=env)
    mdl.Params.TimeLimit = time_limit or 60.0
    mdl.Params.Seed = seed
    mdl.Params.MIPGap = 1e-6
    if threads:
        mdl.Params.Threads = threads
    x = mdl.addMVar(n, vtype=GRB.BINARY, name="x")
    y = mdl.addMVar(m, lb=-GRB.INFINITY, name="y")
    mdl.addConstr(y == inst.B.T @ x)
    mdl.addConstr(x.sum() == inst.K)
    mdl.addConstr(inst.price @ x <= inst.budget)
    for s in range(inst.n_sectors):
        idx = np.flatnonzero(inst.sector == s)
        if len(idx) > inst.sector_cap:
            mdl.addConstr(x[idx].sum() <= inst.sector_cap)
    mdl.setObjective(a * (y @ y) + (a * inst.d - b * inst.mu) @ x, GRB.MINIMIZE)
    if warm_start:
        x.Start = simulated_annealing(inst, seed, time_limit=min(5.0, 0.1 * (time_limit or 60)),
                                      restarts=1)["x"]
    mdl.optimize()
    if mdl.SolCount == 0:
        raise RuntimeError(f"Gurobi found no solution (status {mdl.Status})")
    xs = (x.X > 0.5).astype(int)
    return _classical(xs, optimal=mdl.Status == GRB.OPTIMAL, bound=float(mdl.ObjBound),
                      mip_gap=float(mdl.MIPGap), status=int(mdl.Status), nodes=float(mdl.NodeCount))
