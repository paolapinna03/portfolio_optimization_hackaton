Gap to the SCIP proven optimum (mean ± std over seeds). 'Feasible before repair' = the circuit's own answer, before the classical repair.

| n | solver | qubits | seeds | gap to optimum % | feasible before repair % | time (s) |
|---|---|---|---|---|---|---|
| 10 | Classical exact (SCIP) | – | 5 | 0.00 ± 0.00 | – | 0.11 |
| 10 | QAOA-XY | 10 | 5 | 0.00 ± 0.00 | 100 | 11.22 |
| 10 | PCE | 4 | 5 | 0.00 ± 0.00 | 100 | 0.94 |
| 10 | Same loss, no circuit (classical) | – | 5 | 0.00 ± 0.00 | 100 | 0.02 |
| 10 | PCE, untrained circuit + repair | 4 | 5 | 0.00 ± 0.00 | 100 | 0.00 |
| 10 | Random start + repair | – | 5 | 0.00 ± 0.00 | 60 | 0.00 |
| 20 | Classical exact (SCIP) | – | 5 | 0.00 ± 0.00 | – | 0.10 |
| 20 | QAOA-XY | 20 | 5 | 0.00 ± 0.00 | 100 | 560.81 |
| 20 | PCE | 5 | 5 | 0.00 ± 0.00 | 100 | 2.23 |
| 20 | Same loss, no circuit (classical) | – | 5 | 0.00 ± 0.00 | 100 | 0.03 |
| 20 | PCE, untrained circuit + repair | 5 | 5 | 0.00 ± 0.00 | 100 | 0.00 |
| 20 | Random start + repair | – | 5 | 0.00 ± 0.00 | 40 | 0.00 |
| 50 | Classical exact (SCIP) | – | 5 | 0.00 ± 0.00 | – | 0.14 |
| 50 | PCE | 6 | 5 | 0.00 ± 0.00 | 100 | 4.68 |
| 50 | Same loss, no circuit (classical) | – | 5 | 0.00 ± 0.00 | 100 | 0.04 |
| 50 | PCE, untrained circuit + repair | 6 | 5 | 0.00 ± 0.00 | 100 | 0.00 |
| 50 | Random start + repair | – | 5 | 3.10 ± 5.57 | 0 | 0.00 |
| 100 | Classical exact (SCIP) | – | 5 | 0.00 ± 0.00 | – | 0.25 |
| 100 | PCE | 7 | 5 | 0.17 ± 0.28 | 100 | 53.99 |
| 100 | Same loss, no circuit (classical) | – | 5 | 0.07 ± 0.15 | 100 | 0.10 |
| 100 | PCE, untrained circuit + repair | 7 | 5 | 0.36 ± 0.66 | 100 | 0.05 |
| 100 | Random start + repair | – | 5 | 0.04 ± 0.08 | 0 | 0.00 |
| 200 | Classical exact (SCIP) | – | 5 | 0.00 ± 0.00 | – | 0.38 |
| 200 | PCE | 9 | 5 | 0.07 ± 0.15 | 100 | 95.46 |
| 200 | Same loss, no circuit (classical) | – | 5 | 0.15 ± 0.17 | 100 | 0.09 |
| 200 | PCE, untrained circuit + repair | 9 | 5 | 0.49 ± 0.87 | 80 | 0.08 |
| 200 | Random start + repair | – | 5 | 0.12 ± 0.20 | 20 | 0.00 |
| 500 | Classical exact (SCIP) | – | 5 | 0.00 ± 0.00 | – | 0.82 |
| 500 | PCE | 12 | 5 | 0.06 ± 0.07 | 100 | 323.66 |
| 500 | Same loss, no circuit (classical) | – | 5 | 0.05 ± 0.07 | 100 | 0.34 |
| 500 | PCE, untrained circuit + repair | 12 | 5 | 0.11 ± 0.20 | 0 | 0.59 |
| 500 | Random start + repair | – | 5 | 0.06 ± 0.07 | 0 | 0.02 |
| 1,000 | Classical exact (SCIP) | – | 5 | 0.00 ± 0.00 | – | 1.85 |
| 1,000 | PCE | 14 | 5 | 0.05 ± 0.06 | 100 | 731.44 |
| 1,000 | Same loss, no circuit (classical) | – | 5 | 0.04 ± 0.05 | 100 | 0.70 |
| 1,000 | PCE, untrained circuit + repair | 14 | 5 | 0.36 ± 0.39 | 0 | 1.13 |
| 1,000 | Random start + repair | – | 5 | 0.24 ± 0.19 | 0 | 0.23 |
