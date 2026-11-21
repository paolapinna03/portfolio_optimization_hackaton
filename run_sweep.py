"""Run solvers on the official sweep and append one CSV row per (solver, n, seed).

Examples
    python run_sweep.py --solvers bruteforce miqp sa --sizes 10 20
    python run_sweep.py --solvers sa greedy_ls random_ls miqp --time-limit 60
    python run_sweep.py --solvers sa --sizes 2000 5000 10000 --seeds 0 --out results/large.csv

Scoring uses only inst.objective(x, q=0.5) and inst.is_feasible(x) from the official generator.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
import traceback

import numpy as np

from portfolio_generator import generate
from pohack.core import Q
from pohack.solvers import SOLVERS

OFFICIAL_SIZES = (10, 20, 50, 100, 200, 500, 1000)
FIELDS = ["solver", "n", "seed", "K", "n_sectors", "sector_cap", "objective", "feasible",
          "objective_raw", "feasible_raw", "time_s", "qubits", "encoding", "constraints",
          "error", "extra"]


def run_one(name, inst, seed, time_limit):
    row = dict(solver=name, n=inst.n, seed=seed, K=inst.K, n_sectors=inst.n_sectors,
               sector_cap=inst.sector_cap)
    t0 = time.perf_counter()
    try:
        res = SOLVERS[name](inst, seed=seed, time_limit=time_limit)
    except Exception as e:  # keep the sweep going, record the failure
        row.update(time_s=time.perf_counter() - t0, error=f"{type(e).__name__}: {e}")
        return row, None
    row["time_s"] = time.perf_counter() - t0
    x = np.asarray(res["x"]).astype(int)
    row.update(objective=inst.objective(x, Q), feasible=inst.is_feasible(x),
               qubits=res.get("qubits", ""), encoding=res.get("encoding", ""),
               constraints=res.get("constraints", ""),
               extra=json.dumps(res.get("extra", {}), default=float))
    if res.get("x_raw") is not None:
        xr = np.asarray(res["x_raw"]).astype(int)
        row.update(objective_raw=inst.objective(xr, Q), feasible_raw=inst.is_feasible(xr))
    return row, x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--solvers", nargs="+", default=["sa"], choices=sorted(SOLVERS))
    p.add_argument("--sizes", nargs="+", type=int, default=list(OFFICIAL_SIZES))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--time-limit", type=float, default=60.0, help="seconds per solver call")
    p.add_argument("--out", default="results/sweep.csv")
    a = p.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        if new:
            w.writeheader()
        for n in a.sizes:
            for seed in a.seeds:
                inst = generate(n, seed)
                for name in a.solvers:
                    row, _ = run_one(name, inst, seed, a.time_limit)
                    w.writerow(row)
                    fh.flush()
                    status = row.get("error") or (
                        f"f={row['objective']:+.6f} feas={row['feasible']} t={row['time_s']:.2f}s")
                    print(f"n={n:5d} seed={seed} {name:12s} {status}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        traceback.print_exc()
