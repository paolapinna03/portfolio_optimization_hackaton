"""Summarise sweep CSVs: gap to the best known value per instance, mean ± std over seeds.

    python summarize.py results/*.csv

Reference per (n, seed) = best feasible objective found by ANY solver in the files
(MIQP-optimal when Gurobi proved optimality). Gap % = (f - f_ref) / |f_ref| * 100.
raw_* columns: the solver's portfolio BEFORE repair (x_raw), when the solver reports one;
gap_% / feasible_%: the final portfolio after repair + local search.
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
    # before repair (x_raw): what the solver itself found; NaN for solvers without x_raw
    if "objective_raw" in df:
        raw_ok = df["feasible_raw"].astype(str) == "True"
        df["raw_gap_pct"] = (df["objective_raw"] - df["f_ref"]) / df["f_ref"].abs() * 100
        df.loc[~raw_ok, "raw_gap_pct"] = float("nan")
        df["raw_feasible"] = raw_ok.where(df["objective_raw"].notna())
    else:
        df["raw_gap_pct"] = df["raw_feasible"] = float("nan")
    g = df.groupby(["n", "solver"])
    out = pd.DataFrame({
        "runs": g.size(),
        "raw_feasible_%": g["raw_feasible"].apply(lambda s: 100 * s.dropna().astype(bool).mean()
                                                  if s.notna().any() else float("nan")),
        "raw_gap_%_mean": g["raw_gap_pct"].mean(),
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
