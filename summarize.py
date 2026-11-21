"""Summarise sweep CSVs: gap to the best known value per instance, mean ± std over seeds.

    python summarize.py results/*.csv

Reference per (n, seed) = best feasible objective found by ANY solver in the files
(MIQP-optimal when Gurobi proved optimality). Gap % = (f - f_ref) / |f_ref| * 100.
"""
import sys

import pandas as pd


def main(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df[df["error"].isna()] if "error" in df else df
    feas = df[df["feasible"] == True]  # noqa: E712
    ref = feas.groupby(["n", "seed"])["objective"].min().rename("f_ref")
    df = df.join(ref, on=["n", "seed"])
    df["gap_pct"] = (df["objective"] - df["f_ref"]) / df["f_ref"].abs() * 100
    df.loc[df["feasible"] != True, "gap_pct"] = float("nan")  # noqa: E712
    g = df.groupby(["n", "solver"])
    out = pd.DataFrame({
        "runs": g.size(),
        "feasible_%": g["feasible"].apply(lambda s: 100 * (s == True).mean()),  # noqa: E712
        "gap_%_mean": g["gap_pct"].mean(),
        "gap_%_std": g["gap_pct"].std(),
        "time_s_mean": g["time_s"].mean(),
        "qubits": g["qubits"].max(),
    })
    pd.set_option("display.width", 160)
    print(out.round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or ["results/sweep.csv"])
