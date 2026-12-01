#!/usr/bin/env python3
"""Plots and a summary table from results/timings.csv (written by bench.sh).
Usage (from the repository root):  python3 scripts/plot_bench.py [--csv results/timings.csv] [--cores 6]
Writes: results/summary.csv, figures/total_speedup.png, figures/total_speedup_self.png,
        figures/phase_speedup_<graph>.png, figures/graph_scaling.png.

Speedup in total_speedup.png  = median sequential time / median time of the version (same graph).
Speedup in total_speedup_self.png = the version's own median time at p = 1 / its median time at p
(removes the compiler difference: sequential, OpenMP and Pthreads are built with gcc, Cilk with clang).
Points are medians. Bars are the 25th..75th percentile of the repetitions; the small dash is the best run."""
import argparse
import csv
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PHASES = ["P", "attraction", "build", "masses", "walk"]
ALL = PHASES + ["gradient", "total"]
VERSIONS = ["omp", "pthreads", "cilk"]
STYLE = {"omp": ("OpenMP", "o", "#1f77b4"), "pthreads": ("Pthreads", "s", "#d62728"), "cilk": ("OpenCilk", "^", "#2ca02c")}
NOTE = ("Points: median of the repetitions; bars: 25th-75th percentile; dash: best run. "
        "Sequential, OpenMP and Pthreads built with gcc, OpenCilk with clang.")


def load(path):
    rows = defaultdict(list)          # (graph, version, p) -> list of dict
    meta = {}                         # graph -> (n, nnz, L)
    with open(path) as f:
        for r in csv.DictReader(f):
            key = (r["graph"], r["version"], int(r["threads"]))
            rows[key].append({k: float(r[k]) for k in ALL})
            meta[r["graph"]] = (int(r["n"]), int(r["nnz"]), int(r["L"]))
    return rows, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/timings.csv")
    ap.add_argument("--cores", type=int, default=6, help="physical cores, drawn as a vertical line")
    a = ap.parse_args()
    if not os.path.exists(a.csv):
        sys.exit(f"{a.csv} not found: run scripts/bench.sh first")
    rows, meta = load(a.csv)
    graphs = list(meta)
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    def col(key, c):
        return np.array([r[c] for r in rows[key]])
    med = lambda key, c: float(np.median(col(key, c)))
    pct = lambda key, c, q: float(np.percentile(col(key, c), q))
    best = lambda key, c: float(np.min(col(key, c)))
    threads = sorted({k[2] for k in rows if k[1] != "seq"})

    # ---- summary table
    with open("results/summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["graph", "n", "nnz", "L", "version", "threads", "reps"] + [c + "_median_s" for c in ALL] +
                   ["total_best_s", "total_p25_s", "total_p75_s", "speedup_vs_seq", "speedup_vs_own_p1", "efficiency_vs_seq"])
        for g in graphs:
            ts = med((g, "seq", 1), "total")
            for ver in ["seq"] + VERSIONS:
                for p in ([1] if ver == "seq" else threads):
                    key = (g, ver, p)
                    if key not in rows:
                        continue
                    t = med(key, "total")
                    own = med((g, ver, 1), "total") / t if (g, ver, 1) in rows else float("nan")
                    w.writerow([g, meta[g][0], meta[g][1], meta[g][2], ver, p, len(rows[key])] +
                               [f"{med(key, c):.6f}" for c in ALL] +
                               [f"{best(key, 'total'):.6f}", f"{pct(key, 'total', 25):.6f}", f"{pct(key, 'total', 75):.6f}",
                                f"{ts / t:.2f}", f"{own:.2f}", f"{ts / t / p:.2f}"])
    print("wrote results/summary.csv")
    print(f"{'graph':16s} {'version':9s} " + " ".join(f"p={p:<5d}" for p in threads) + "  (total speedup vs sequential | vs own p=1)")
    for g in graphs:
        ts = med((g, "seq", 1), "total")
        for ver in VERSIONS:
            ps = [p for p in threads if (g, ver, p) in rows]
            vs = " ".join(f"{ts / med((g, ver, p), 'total'):<7.2f}" for p in ps)
            own = " ".join(f"{med((g, ver, 1), 'total') / med((g, ver, p), 'total'):<7.2f}" for p in ps)
            print(f"{g:16s} {ver:9s} {vs} | {own}")

    def vline(ax):
        ax.axvline(a.cores, color="gray", ls=":", lw=1)
        ax.text(a.cores, ax.get_ylim()[1] * 0.03, f" {a.cores} cores", color="gray", fontsize=8, va="bottom")

    # ---- figures 1 and 2: total speedup vs p (baseline: sequential run, or the version's own p = 1)
    for baseline, fname, ylabel in [("seq", "total_speedup.png", "speedup vs the sequential program"),
                                    ("self", "total_speedup_self.png", "speedup vs the same version at p = 1")]:
        fig, axes = plt.subplots(1, len(graphs), figsize=(5 * len(graphs), 4.6), squeeze=False)
        for ax, g in zip(axes[0], graphs):
            ax.plot(threads, threads, "k--", lw=1, label="ideal")
            for ver in VERSIONS:
                ps = [p for p in threads if (g, ver, p) in rows]
                base = med((g, "seq", 1), "total") if baseline == "seq" else med((g, ver, 1), "total")
                y = np.array([base / med((g, ver, p), "total") for p in ps])
                lo = np.array([base / pct((g, ver, p), "total", 75) for p in ps])   # slower runs -> lower speedup
                hi = np.array([base / pct((g, ver, p), "total", 25) for p in ps])
                top = [base / best((g, ver, p), "total") for p in ps]
                name, mk, c = STYLE[ver]
                ax.errorbar(ps, y, yerr=[y - lo, hi - y], marker=mk, color=c, label=name, capsize=2)
                ax.plot(ps, top, linestyle="none", marker="_", markersize=9, color=c, alpha=.8)
            ax.set_title(f"{g}\nn={meta[g][0]:,}, nnz={meta[g][1]:,}, L={meta[g][2]}", fontsize=10)
            ax.set_xlabel("threads p"); ax.set_ylabel(ylabel, fontsize=9); ax.grid(alpha=.3)
            ax.set_xticks(sorted(set([1] + threads)))
            vline(ax)
            ax.legend(fontsize=8, loc="upper left")
        fig.text(0.5, 0.005, NOTE, ha="center", fontsize=7.5)
        fig.tight_layout(rect=[0, 0.03, 1, 1]); fig.savefig(f"figures/{fname}", dpi=140); plt.close(fig)

    # ---- figure 3: speedup of every phase, one figure per graph (baseline: sequential run)
    for g in graphs:
        fig, axes = plt.subplots(1, len(PHASES), figsize=(4 * len(PHASES), 4.0), squeeze=False)
        for ax, ph in zip(axes[0], PHASES):
            ts = med((g, "seq", 1), ph)
            ax.plot(threads, threads, "k--", lw=1)
            for ver in VERSIONS:
                ps = [p for p in threads if (g, ver, p) in rows]
                y = [ts / med((g, ver, p), ph) for p in ps]
                name, mk, c = STYLE[ver]
                ax.plot(ps, y, marker=mk, color=c, label=name)
            ax.axhline(1.0, color="gray", lw=.8, ls=":")
            ax.set_title(f"{ph} (sequential {ts * 1000:.2f} ms)", fontsize=10)
            ax.set_xlabel("threads p"); ax.grid(alpha=.3); ax.set_xticks(sorted(set([1] + threads)))
            vline(ax)
        axes[0][0].set_ylabel("speedup vs sequential (median)"); axes[0][0].legend(fontsize=8)
        fig.suptitle(g); fig.tight_layout()
        fig.savefig(f"figures/phase_speedup_{g}.png", dpi=140); plt.close(fig)

    # ---- figure 4: sequential time of each phase across the graphs
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (idx, xl) in zip(axes, [(0, "nodes n"), (1, "nonzeros nnz (2 x edges)")]):
        xs = [meta[g][idx] for g in graphs]
        order = np.argsort(xs)
        for ph in PHASES:
            ax.plot([xs[i] for i in order], [med((graphs[i], "seq", 1), ph) for i in order], marker="o", label=ph)
        ymin = min(med((g, "seq", 1), ph) for g in graphs for ph in PHASES)
        for i in order:
            ax.annotate(graphs[i], (xs[i], ymin), fontsize=7, rotation=90, va="bottom")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(xl); ax.set_ylabel("sequential time (s)"); ax.grid(alpha=.3, which="both")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig("figures/graph_scaling.png", dpi=140); plt.close(fig)
    print("wrote figures/total_speedup.png, total_speedup_self.png, phase_speedup_<graph>.png, graph_scaling.png")


if __name__ == "__main__":
    main()
