"""Presentation figures and table: only what explains the project's results.

    python make_figures.py                      # reads results/{classical,pce,qaoa}.csv
    python make_figures.py results/a.csv results/b.csv

Four figures in figures/, each answering one question:

    1_qubits.png              Why PCE?        qubits needed: one qubit per asset (QAOA) vs PCE
    2_classical_vs_quantum.png How good / how fast?  gap to the proven optimum and time, quantum vs exact classical
    3_does_the_circuit_help.png What does the trained PCE circuit add?  its output BEFORE any repair,
                              vs untrained circuit, random start, and the same loss without a circuit
    4_qaoa_probability.png    Does QAOA learn?  probability on the optimum vs random guess
    5_noise.png               What would noise do?  PCE gap vs gate error (results/noise.txt, separate experiment)

and tables/summary.md (+ .csv, .tex).

Solvers shown (everything else in the CSVs is ignored):
    miqp_scip   exact classical reference (proven optimum)
    qaoa_xy     quantum, n <= 20
    pce         quantum, n >= 50
    random_ls   random portfolio + the same repair as the quantum solvers (ablation)
    pce_random  PCE with a random, untrained circuit (ablation, if present)
    pce_free    same PCE loss optimised over free classical variables, no circuit (ablation)

Gap % = (f - f_opt) / |f_opt| * 100, with f_opt the SCIP optimum of the same (n, seed)
(or the best feasible value found, if SCIP did not run on it). Rows with errors are ignored.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SHOWN = ["miqp_scip", "qaoa_xy", "pce", "pce_free", "pce_random", "random_ls"]
QUANTUM = ["qaoa_xy", "pce"]
COLORS = {"miqp_scip": "#52514e", "qaoa_xy": "#eb6834", "pce": "#2a78d6", "pce_free": "#008300",
          "random_ls": "#e87ba4", "pce_random": "#6250d6", "quantum": "#2a78d6"}
LABELS = {"miqp_scip": "Classical exact (SCIP)", "qaoa_xy": "QAOA-XY", "pce": "PCE",
          "pce_free": "Same loss, no circuit (classical)",
          "random_ls": "Random start + repair", "pce_random": "PCE, untrained circuit + repair"}
SHORT = {"pce": "PCE, trained circuit", "pce_free": "Same loss, no circuit (classical relaxation)",
         "pce_random": "PCE, untrained circuit", "random_ls": "Random portfolio"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 13, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2.2, "lines.markersize": 8, "legend.frameon": False,
})


# ------------------------------------------------------------------ data
def load(paths):
    frames = [pd.read_csv(p) for p in paths if os.path.getsize(p) > 0]
    if not frames:
        raise SystemExit("no result CSVs found in results/")
    df = pd.concat(frames, ignore_index=True)
    if "error" in df:
        df = df[df["error"].isna()]
    df = df.drop_duplicates(["solver", "n", "seed"], keep="last")
    for col in ("feasible", "feasible_raw"):
        if col not in df:
            df[col] = np.nan
        df[col] = df[col].map(lambda v: str(v).strip().lower() == "true" if pd.notna(v) else np.nan)
    if "objective_raw" not in df:
        df["objective_raw"] = np.nan
    # reference: SCIP optimum if present, else best feasible value of any solver in the files
    feas = df[df.feasible == True]  # noqa: E712
    best = feas.groupby(["n", "seed"])["objective"].min()
    scip = feas[feas.solver == "miqp_scip"].set_index(["n", "seed"])["objective"]
    ref = best.copy()
    ref.loc[scip.index] = scip
    df = df[df.solver.isin(SHOWN)].join(ref.rename("f_ref"), on=["n", "seed"])
    df["gap"] = np.where(df.feasible == True, (df.objective - df.f_ref) / df.f_ref.abs() * 100, np.nan)  # noqa: E712
    df["gap_raw"] = np.where(df.feasible_raw == True,  # noqa: E712
                             (df.objective_raw - df.f_ref) / df.f_ref.abs() * 100, np.nan)
    df["extra_d"] = df.get("extra", pd.Series(index=df.index, dtype=object)).map(
        lambda s: json.loads(s) if isinstance(s, str) and s.startswith("{") else {})
    df["qubits"] = pd.to_numeric(df.get("qubits"), errors="coerce")
    return df


def agg(df):
    g = df.groupby(["solver", "n"])
    return pd.DataFrame({
        "seeds": g.size(), "gap": g.gap.mean(), "gap_std": g.gap.std(),
        "feasible": g.feasible.mean() * 100, "raw_feasible": g.feasible_raw.mean() * 100,
        "raw_gap": g.gap_raw.mean(), "time": g.time_s.mean(), "qubits": g.qubits.max(),
    }).reset_index()


# ------------------------------------------------------------------ table
def write_tables(a, outdir):
    os.makedirs(outdir, exist_ok=True)
    a.round(4).to_csv(os.path.join(outdir, "summary.csv"), index=False)
    head = ["n", "solver", "qubits", "seeds", "gap to optimum %", "feasible before repair %", "time (s)"]
    rows = []
    order = {s: i for i, s in enumerate(SHOWN)}
    for _, r in a.sort_values(["n", "solver"], key=lambda c: c.map(order) if c.name == "solver" else c).iterrows():
        gap = "–" if pd.isna(r.gap) else (f"{r.gap:.2f}" if pd.isna(r.gap_std) else f"{r.gap:.2f} ± {r.gap_std:.2f}")
        rows.append([f"{int(r.n):,}", LABELS[r.solver],
                     "–" if pd.isna(r.qubits) or r.qubits == 0 else str(int(r.qubits)),
                     str(int(r.seeds)), gap,
                     "–" if pd.isna(r.raw_feasible) else f"{r.raw_feasible:.0f}", f"{r.time:.2f}"])
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
    with open(os.path.join(outdir, "summary.md"), "w") as fh:
        fh.write("Gap to the SCIP proven optimum (mean ± std over seeds). "
                 "'Feasible before repair' = the circuit's own answer, before the classical repair.\n\n"
                 + "\n".join(md) + "\n")
    tex = ["\\begin{tabular}{rlrrlrr}", "\\toprule", " & ".join(head).replace("%", "\\%") + " \\\\", "\\midrule"]
    tex += [" & ".join(c.replace("±", "$\\pm$") for c in r) + " \\\\" for r in rows]
    tex += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(outdir, "summary.tex"), "w") as fh:
        fh.write("\n".join(tex) + "\n")


# ------------------------------------------------------------------ helpers
def _save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def _header(fig, title, subtitle=None):
    """Title only (wrapped to the figure width); the subtitle is kept as a speaker note, not drawn."""
    import textwrap
    size = 16
    width = int(fig.get_figwidth() * 72 / (0.58 * size))      # approx. characters per line
    fig.text(0.01, 1.02, "\n".join(textwrap.wrap(title, width)), fontsize=size,
             fontweight="bold", va="bottom", ha="left", linespacing=1.3)


def _n_axis(ax, ns):
    ns = sorted(ns)
    ticks = [ns[0]]
    for n in ns[1:]:            # drop ticks too close on a log axis, so labels never collide
        if n / ticks[-1] >= 1.9:
            ticks.append(n)
    ax.set_xscale("log")
    ax.set_xlim(ns[0] / 1.3, ns[-1] * 1.3)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{n:,}" for n in ticks])
    ax.minorticks_off()
    ax.set_xlabel("number of assets n")


# ------------------------------------------------------------------ 1. qubits
def fig_qubits(a, path):
    def nq(n, k=3):
        q = k
        while 3 * math.comb(q, k) < n:
            q += 1
        return q

    ns = np.unique(np.round(np.logspace(1, 4, 80)).astype(int))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ns, ns, color=COLORS["qaoa_xy"])
    ax.step(ns, [nq(int(n)) for n in ns], where="post", color=COLORS["pce"])
    # direct labels instead of a legend
    ax.text(1300, 1300 * 1.5, "QAOA", color=COLORS["qaoa_xy"], fontsize=13,
            fontweight="bold", ha="right")
    ax.text(1500, 8, "PCE (k = 3)", color=COLORS["pce"],
            fontsize=13, fontweight="bold", ha="left", va="top")
    meas = a[a.solver.isin(QUANTUM)].dropna(subset=["qubits"])
    for s in QUANTUM:
        q = meas[meas.solver == s]
        if not q.empty:
            ax.scatter(q.n, q.qubits, s=70, color=COLORS[s], edgecolor=SURFACE, linewidth=2, zorder=5)
    ax.axhline(30, color=INK2, lw=1, ls=":")
    ax.text(11, 33, "≈ 30 qubits: simulation limit", color=INK2, fontsize=11)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis, ticks in ((ax.xaxis, [10, 20, 50, 100, 200, 500, 1000, 10000]),
                        (ax.yaxis, [5, 10, 30, 100, 1000, 10000])):
        axis.set_ticks(ticks)
        axis.set_ticklabels([f"{t:,}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("number of assets n")
    ax.set_ylabel("qubits")
    _header(fig, "Asset encoding: qubits needed vs number of assets",
            "QAOA needs one qubit per asset and stops at n ≈ 20; dots = runs in our results")
    _save(fig, path)


# ------------------------------------------------------------------ 2. classical vs quantum
def _quantum_line(a):
    """Best available quantum solver per n: QAOA where it ran, PCE elsewhere."""
    q = a[a.solver.isin(QUANTUM)].sort_values("solver", key=lambda c: c.map({"qaoa_xy": 0, "pce": 1}))
    return q.drop_duplicates("n").sort_values("n")


def _fmt_time(s):
    if s < 1:
        return f"{s:.1f} s"
    if s < 60:
        return f"{s:.0f} s"
    return f"{s / 60:.0f} min"


def fig_classical_vs_quantum(a, path):
    """Two plain messages: quantum is close to the optimum; classical is exact and much faster."""
    scip = a[a.solver == "miqp_scip"].set_index("n")
    qline = _quantum_line(a).set_index("n")
    if qline.empty:
        return
    ns = sorted(set(scip.index) & set(qline.index)) or sorted(qline.index)
    all_n = sorted(set(scip.index) | set(qline.index))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    # left: quality as lines over n, classical and quantum on the same axes (same x as the time panel)
    gaps = qline.reindex(ns).gap.fillna(0)
    top = max(0.25, float(gaps.max()) * 1.4)
    ax1.plot(scip.index, scip.gap.fillna(0), color=COLORS["miqp_scip"], marker="o", zorder=3)
    for s in QUANTUM:
        q = qline[qline.solver == s]
        if q.empty:
            continue
        ax1.plot(q.index, q.gap, color=COLORS[s], marker="o", zorder=4)
        for n, g in q.gap.items():
            if g > 0.005:                                 # label only the points above zero
                ax1.annotate(f"{g:.2f} %", (n, g), xytext=(8, 8), textcoords="offset points",
                             ha="left", va="bottom", fontsize=11, color=INK)
    _n_axis(ax1, all_n)
    ax1.set_ylim(-top * 0.06, top)
    ax1.set_yticks([0, 0.1, 0.2])
    ax1.set_yticklabels(["0 %", "0.1 %", "0.2 %"])
    ax1.set_ylabel("gap to optimum (%)")
    ax1.set_title("Quality")
    # direct labels instead of a legend
    ax1.text(all_n[-1], top * 0.02, "SCIP (exact)", color=COLORS["miqp_scip"],
             fontsize=12, fontweight="bold", ha="right", va="bottom")
    for s, name in (("qaoa_xy", "QAOA"), ("pce", "PCE")):
        q = qline[qline.solver == s]
        if not q.empty:
            if s == "qaoa_xy":      # centred above its segment, clear of the y-axis labels
                n0 = q.index.max()
                ax1.annotate(name, (n0, q.gap[n0]), xytext=(0, 12), textcoords="offset points",
                             ha="center", color=COLORS[s], fontsize=12, fontweight="bold")
            else:
                n0 = q.index.min()
                ax1.annotate(name, (n0, q.gap[n0]), xytext=(-10, 12), textcoords="offset points",
                             ha="right", color=COLORS[s], fontsize=12, fontweight="bold")

    # right: time, direct labels at the line ends instead of a legend
    ax2.plot(scip.index, scip.time, color=COLORS["miqp_scip"], marker="o")
    for s in QUANTUM:
        q = qline[qline.solver == s]
        if not q.empty:
            ax2.plot(q.index, q.time, color=COLORS[s], marker="o")
    _n_axis(ax2, sorted(set(scip.index) | set(qline.index)))
    ax2.set_yscale("log")
    tt = [(0.1, "0.1 s"), (1, "1 s"), (10, "10 s"), (60, "1 min"), (600, "10 min"), (3600, "1 h")]
    lo, hi = ax2.get_ylim()
    tt = [t for t in tt if lo <= t[0] <= hi * 1.5]
    ax2.set_yticks([t for t, _ in tt])
    ax2.set_yticklabels([lab for _, lab in tt])
    ax2.minorticks_off()
    ax2.set_ylabel("time per instance")
    ax2.set_title("Time")

    def end_label(x, y, text, color, va="center"):
        ax2.annotate(text, (x, y), xytext=(8, 0), textcoords="offset points", color=color,
                     fontsize=12, fontweight="bold", va=va)

    if not scip.empty:
        n_last = scip.index.max()
        end_label(n_last, scip.time[n_last], f"SCIP\n{_fmt_time(scip.time[n_last])}", COLORS["miqp_scip"])
    for s, name in (("pce", "PCE"), ("qaoa_xy", "QAOA")):
        q = qline[qline.solver == s]
        if not q.empty:
            n_last = q.index.max()
            end_label(n_last, q.time[n_last], f"{name}\n{_fmt_time(q.time[n_last])}", COLORS[s])
    ax2.set_xlim(right=ax2.get_xlim()[1] * 2.2)    # room for the end labels

    common = sorted(set(scip.index) & set(qline.index))
    ratio = (qline.time[common] / scip.time[common]) if common else pd.Series(dtype=float)
    def _round2(v):                     # two significant figures: 5774 -> 5,800
        return f"{float(f'{v:.2g}'):,.0f}"
    slower = f", but {_round2(ratio.min())}–{_round2(ratio.max())}× slower" if len(ratio) else ""
    _header(fig, "Solution quality and runtime vs number of assets",
            "same instances, average of 5 seeds; quantum = noise-free simulation, after the same "
            "classical repair; SCIP proves its answer is the best possible")
    fig.tight_layout()
    _save(fig, path)


# ------------------------------------------------------------------ 3. does the circuit help
def fig_circuit_help(df, path):
    """One message: training the PCE circuit is what makes it work.

    Circuit output BEFORE any classical repair, pooled over all runs with n >= 50
    (at n <= 20 every method trivially finds the optimum). One bar per method:
    bar = average distance from the optimum of its valid portfolios; text = how often it was valid.
    """
    rows = [("pce_random", "Untrained circuit"),
            ("random_ls", "Random portfolio"),
            ("pce", "Trained PCE circuit"),
            ("pce_free", "Classical relaxation\n(same loss, no circuit)")]
    d = df[(df.n >= 50) & df.solver.isin([r[0] for r in rows])]
    if "pce" not in set(d.solver):
        return
    stats = []
    for s, name in rows:
        q = d[d.solver == s]
        if q.empty:
            continue
        valid = float(q.feasible_raw.mean() * 100)
        gap = float(q.gap_raw.mean()) if q.gap_raw.notna().any() else np.nan
        stats.append((s, name, valid, gap))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ys = np.arange(len(stats))[::-1]
    gmax = np.nanmax([g for *_, g in stats])
    for y, (s, name, valid, gap) in zip(ys, stats):
        if not np.isnan(gap):
            ax.barh(y, gap, height=0.6, color=COLORS[s])
        label = (f"{gap:.0f} %" if gap >= 10 else f"{gap:.1f} %") if not np.isnan(gap) else "—"
        ax.text((0 if np.isnan(gap) else gap) + gmax * 0.015, y,
                f"{label}   (valid {valid:.0f} %)",
                va="center", ha="left", fontsize=13, color=INK,
                fontweight="bold" if s == "pce" else "normal")
    ax.set_yticks(ys)
    ax.set_yticklabels([name for _, name, *_ in stats], fontsize=13)
    ax.set_xlim(0, gmax * 1.45)
    ax.set_xlabel("gap to optimum before repair (%)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    _header(fig, "PCE solution quality before repair vs baselines",
            "portfolio read straight from each method, before any classical repair; "
            f"all runs with n = 50–1,000 assets, 5 seeds each")
    fig.tight_layout()
    _save(fig, path)


# ------------------------------------------------------------------ 4. QAOA probability
def fig_qaoa_prob(df, path):
    d = df[df.solver == "qaoa_xy"].copy()
    d["p_opt"] = d.extra_d.map(lambda e: e.get("p_optimal", np.nan))
    d["p_uni"] = d.extra_d.map(lambda e: e.get("p_uniform", np.nan))
    d = d.dropna(subset=["p_opt"])
    if d.empty:
        return
    g = d.groupby("n").agg(p=("p_opt", "mean"), s=("p_opt", "std"), u=("p_uni", "mean"),
                           seeds=("seed", "count")).reset_index()
    g["s"] = g.s.fillna(0)
    fig, ax = plt.subplots(figsize=(8, 5))
    xs = np.arange(len(g))
    ax.bar(xs - 0.2, g.u, width=0.38, color="#c3c2b7", label="random guess")
    ax.bar(xs + 0.2, g.p, width=0.38, color=COLORS["qaoa_xy"], label="QAOA-XY",
           yerr=g.s, capsize=5, error_kw=dict(ecolor=INK2, lw=1.2))
    for x, p, s, u in zip(xs, g.p, g.s, g.u):
        ax.text(x + 0.2, p + s, f"{p / u:.0f}×\n", ha="center", va="bottom", fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"n = {n}" for n in g.n])
    ax.set_ylim(0, float((g.p + g.s).max()) * 1.3)
    ax.set_ylabel("probability of the optimum")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    _header(fig, "QAOA probability of measuring the optimal portfolio",
            "after training vs picking a portfolio with K assets at random")
    _save(fig, path)


# ------------------------------------------------------------------ 5. noise (separate experiment)
def load_noise(path):
    """Parse results/noise.txt (whitespace table: n seed qubits gates p shots gap% valid)."""
    rows = []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 8 and parts[0].isdigit():
                n, seed, qb, gates, pg, shots, gap, valid = parts
                rows.append(dict(n=int(n), seed=int(seed), qubits=int(qb), gates=int(gates),
                                 p=float(pg), shots=shots, gap=float(gap), valid=valid == "True"))
    return pd.DataFrame(rows)


def fig_noise(path_txt, path):
    if not os.path.exists(path_txt):
        return
    d = load_noise(path_txt)
    if d.empty:
        return
    g = d.groupby(["n", "shots", "p"]).agg(gap=("gap", "mean"), invalid=("valid", lambda v: int((~v).sum())),
                                           runs=("valid", "size"), gates=("gates", "max"),
                                           qubits=("qubits", "max")).reset_index()
    g = g[g.shots == "1000"]                 # realistic readout only: 1000 measurements
    ps = sorted(g.p.unique())
    xs = {p: i for i, p in enumerate(ps)}
    ns = sorted(g.n.unique())
    colors = {ns[0]: COLORS["pce"], ns[-1]: "#e34948"}
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for n in ns:
        q = g[g.n == n].sort_values("p")
        c = colors[n]
        x = [xs[p] for p in q.p]
        ax.plot(x, q.gap, color=c, marker="o", markersize=9)
        info = q.iloc[0]
        ax.annotate(f"n = {n}\n{info.gates} gates", (x[-1], q.gap.iloc[-1]),
                    xytext=(14, 0), textcoords="offset points", va="center", color=c,
                    fontsize=12, fontweight="bold")
        for xi, (_, r) in zip(x, q.iterrows()):     # value on every point
            txt = f"{r.gap:.0f} %" if r.gap >= 10 else f"{r.gap:.1f} %"
            if r.invalid:
                txt += f"  ({r.invalid}/{r.runs} invalid)"
            above = n == ns[-1]
            # points above: label up-left, so a rising line never runs through it
            ax.annotate(txt, (xi, r.gap), xytext=(-6, 10) if above else (0, -16), textcoords="offset points",
                        ha="right" if above else "center", va="bottom" if above else "top",
                        fontsize=12, color=c)
    ax.set_xticks(range(len(ps)))
    ax.set_xticklabels(["0" if p == 0 else f"{p * 100:g} %" for p in ps])
    ax.set_xlim(-0.35, len(ps) - 1 + 1.1)       # room for the line labels on the right
    ax.set_xlabel("gate error rate")
    ymax = float(g.gap.max()) * 1.25
    ax.set_ylim(-0.12 * ymax, ymax)
    ax.set_yticks([0, 5, 10, 15])
    ax.set_yticklabels(["0 %", "5 %", "10 %", "15 %"])
    ax.set_ylabel("gap to optimum before repair (%)")
    ax.grid(axis="x", visible=False)
    big = g[g.n == ns[-1]].sort_values("p")
    _header(fig, "PCE solution quality under gate noise",
            "PCE trained without noise, then read out on a simulated noisy device (1000 measurements); "
            "average of 3 runs, before repair")
    _save(fig, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="*")
    p.add_argument("--out", default="figures")
    p.add_argument("--tables", default="tables")
    args = p.parse_args()
    official = [f"results/{f}.csv" for f in ("classical", "pce", "qaoa")]
    if args.csv:
        paths = args.csv
    elif all(os.path.exists(p) for p in official):
        paths = official          # the full sweep; ignores older test CSVs in results/
    else:
        paths = sorted(glob.glob("results/*.csv"))
    print("reading", ", ".join(paths))
    df = load(paths)
    a = agg(df)
    os.makedirs(args.out, exist_ok=True)
    write_tables(a, args.tables)
    print("wrote", os.path.join(args.tables, "summary.md"))
    fig_qubits(a, os.path.join(args.out, "1_qubits.png"))
    fig_classical_vs_quantum(a, os.path.join(args.out, "2_classical_vs_quantum.png"))
    fig_circuit_help(df, os.path.join(args.out, "3_does_the_circuit_help.png"))
    fig_qaoa_prob(df, os.path.join(args.out, "4_qaoa_probability.png"))
    fig_noise("results/noise.txt", os.path.join(args.out, "5_noise.png"))


if __name__ == "__main__":
    main()
