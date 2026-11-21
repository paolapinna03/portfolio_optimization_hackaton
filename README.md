# Portfolio Optimization with Quantum Computing

Amsterdam Qiskit Fall Fest Hackathon, 21 Nov 2026, Topic 1. The challenge: see `Topic 1.pdf` and
`Portfolio_Generator_Participant_Guide.md`. `portfolio_generator.py` is the official generator and
**must stay unmodified**.

## Problem (single-period, binary selection)

Choose x ∈ {0,1}ⁿ, equal weights w = x/K, and minimise

    f(x) = q·wᵀΣw − (1−q)·μᵀw,   q = 0.5,   Σ = BBᵀ + diag(d)

subject to: exactly K assets · total price ≤ budget · at most `sector_cap` assets per sector.
The only official judges are `inst.objective(x)` and `inst.is_feasible(x)`.

## Setup

```bash
uv venv .venv --python cpython-3.12-macos-aarch64-none   # on Apple Silicon: native arm64
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

## Layout

```
portfolio_generator.py        official generator (do not edit)
pohack/core.py                solver interface, fast objective, O(K·n·m) swap deltas
pohack/repair.py              repair() + local_search(): common classical post-processing
pohack/solvers/classical.py   benchmark: bruteforce, greedy_ls, random_ls, sa, miqp_scip, miqp
pohack/solvers/template_quantum.py   copy this to start QAOA / PCE
pohack/solvers/__init__.py    SOLVERS registry (add yours here)
run_sweep.py                  runs solvers × sizes × seeds, appends rows to a CSV
summarize.py                  gap to best known, mean ± std over seeds
```

## Solver interface

```python
def solve(inst, seed=0, time_limit=None) -> dict:
    return {"x": x,              # final 0/1 portfolio
            "x_raw": x_raw,      # before repair (quantum solvers: always report it)
            "qubits": 12, "encoding": "...", "constraints": "...", "extra": {...}}
```

## Running

```bash
python run_sweep.py --solvers miqp_scip sa greedy_ls random_ls          # official sweep, 5 seeds
python run_sweep.py --solvers bruteforce miqp_scip --sizes 10 20 50 --seeds 0
python summarize.py results/sweep.csv
```

## Classical benchmark: first findings (seed 0)

| n | K | exact optimum (SCIP) | time | SA gap | greedy+LS gap |
|---|---|---|---|---|---|
| 10–50 | 2–5 | = brute force | < 1 s | 0 % | 0 % |
| 100 | 10 | −0.035949, proven optimal | 0.1 s | 0 % | 1.5 % |
| 200 | 20 | −0.038044, proven optimal | 0.2 s | 0 % | 3.4 % |
| 500 | 50 | −0.039983, proven optimal | 0.5 s | 0 % | 2.1 % |
| 1000 | 100 | −0.038329, proven optimal | 1.1 s | 0.02 % | 3.7 % |
| 2000 | 200 | −0.038613, gap 5e-7 | 2.5 s | 0 % | – |
| 5000 | 500 | −0.039447, proven optimal | 14 s | 0.007 % (66 s) | – |
| 10000 | 1000 | −0.038773, proven optimal | 87 s | too slow, to optimise | – |

The factor form (only m = 1 + sectors + 3 quadratic variables) makes the MIQP easy: **every official
size is solved to proven optimality in seconds.** So we report quantum results as the gap to a
*certified* optimum, which is a stronger benchmark than most teams will have.

Notes:
- The free pip Gurobi licence rejects models above n = 100 ("Model too large"). Use `miqp_scip`,
  or get a free academic Gurobi licence.
- Budget is the binding constraint from n = 100 up (the top-K by μ is over budget by 27–72 %).
  For n ≤ 20 the sector cap equals K, so it never binds.
