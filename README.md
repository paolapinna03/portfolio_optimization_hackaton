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
uv venv ~/.venvs/pohack --python cpython-3.12-macos-aarch64-none   # Apple Silicon: native arm64
uv pip install --python ~/.venvs/pohack/bin/python -r requirements.txt
source ~/.venvs/pohack/bin/activate
```

Keep the virtual environment **outside** iCloud-synced folders (Desktop, Documents). With
"Optimise Mac Storage" on and a nearly full disk, macOS evicts files there and Python then reads
empty files, which shows up as random `ImportError`s.

## Layout

```
portfolio_generator.py        official generator (do not edit)
pohack/core.py                solver interface, fast objective, O(K·n·m) swap deltas
pohack/repair.py              repair() + local_search(): common classical post-processing
pohack/hamiltonian.py         QUBO / Ising Hamiltonian from an instance (normalised, with penalties)
pohack/solvers/classical.py   benchmark: bruteforce, greedy_ls, random_ls, sa, miqp_scip, miqp
pohack/solvers/qaoa_xy.py     QAOA, XY mixer on a Dicke state (PennyLane), n <= 20
pohack/encodings/ising.py     QUBO variants (unbalanced / slack budget), Qiskit + PennyLane adapters,
                              XY mixer, Dicke state, CVaR; from_hamiltonian() wraps hamiltonian.py
pohack/encodings/pce.py       Pauli Correlation Encoding k=3: numpy statevector, adjoint gradients
pohack/solvers/pce.py         PCE solver (`pce`): 6 qubits at n=50, 14 at n=1000
tests/                        test_ising.py, test_pce.py, test_adapters.py (needs qiskit+pennylane)
Carlos/                       Carlos's original QAOA prototype (structure reused in qaoa_xy.py)
pohack/solvers/template_quantum.py   copy this to start QAOA / PCE
pohack/solvers/__init__.py    SOLVERS registry (add yours here)
run_sweep.py                  runs solvers × sizes × seeds, appends rows to a CSV
summarize.py                  gap to best known, mean ± std over seeds
make_figures.py               presentation figures (figures/*.png) and tables (tables/summary.md|csv|tex)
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
python make_figures.py                      # all results/*.csv -> figures/ and tables/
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

## Quantum solver 1: QAOA-XY (`qaoa_xy`, n = 10 and 20)

| Item | Choice |
|---|---|
| Encoding | one qubit per asset: n qubits (10 or 20) |
| Initial state | Dicke state \|D(n, K)⟩: all portfolios with exactly K assets, equal amplitude |
| Mixer | XY ring (XX + YY on neighbouring qubits, parity order): conserves the number of 1s |
| Cardinality | **exact by construction** (Dicke state + XY mixer), no penalty |
| Budget | **pairwise conflict penalty** λ·xᵢxⱼ for every pair with pᵢ + pⱼ + (cheapest K−2 others) > budget. Valid cut for any K and **exact for K = 2**, which is every n ≤ 20 in the official sweep |
| Sector cap | cap ≥ K at n ≤ 20, cannot bind, omitted (unbalanced penalisation is used if cap < K) |
| Loss | CVaR₀.₂ of the energy over exact statevector probabilities |
| Schedule | p = 1 → 3 layers, each warm-started from the previous one (linear-ramp interpolation), COBYLA |
| Readout | best feasible portfolio among the 10 most probable ones, then repair + at most 10 swaps |
| Simulator | PennyLane `lightning.qubit`, noise-free statevector |

Why the pairwise penalty: the unbalanced penalisation (Montañez-Barrera 2022, no slack qubits)
was tuned on seeds 100–139 (outside the official 0–4). Its best weights still put the
Hamiltonian's ground state on the true optimum in only 71 % of cases, because it also penalises
portfolios that spend much less than the budget. The pairwise penalty gets it right in
90 / 90 cases (tuning and official seeds, n = 10 and 20).

Speed: the cost layer exp(−iγH_C) is applied as one diagonal unitary instead of ~200
RZ/IsingZZ gates. Checked to give identical probabilities (to 1e-10) to the gate-by-gate circuit.

First results (seed 0):

| n | qubits | QAOA bitstring = exact optimum (before repair)? | P(optimum) | uniform P | time |
|---|---|---|---|---|---|
| 10 | 10 | yes | 0.205 | 0.022 | 1.4 s |
| 20 | 20 | yes | 0.075 | 0.005 | 328 s (before the speed-up) |
