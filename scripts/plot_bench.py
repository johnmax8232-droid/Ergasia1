#!/usr/bin/env python3
"""Plots and a summary table from results/timings.csv (written by bench.sh).
Usage (from the repository root):  python3 scripts/plot_bench.py
Writes: results/summary.csv, figures/total_speedup.png, figures/phase_speedup_<graph>.png,
        figures/graph_scaling.png.
Speedup = median sequential time / median time of the version, on the same graph (error bars: min..max
over repetitions). The sequential program is built with gcc, the Cilk one with clang."""
import csv
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CSV = "results/timings.csv"
PHASES = ["P", "attraction", "build", "masses", "walk"]
ALL = PHASES + ["gradient", "total"]
VERSIONS = ["omp", "pthreads", "cilk"]
STYLE = {"omp": ("OpenMP", "o", "#1f77b4"), "pthreads": ("Pthreads", "s", "#d62728"), "cilk": ("OpenCilk", "^", "#2ca02c")}


def load():
    rows = defaultdict(list)          # (graph, version, p) -> list of dict
    meta = {}                         # graph -> (n, nnz, L)
    with open(CSV) as f:
        for r in csv.DictReader(f):
            key = (r["graph"], r["version"], int(r["threads"]))
            rows[key].append({k: float(r[k]) for k in ALL})
            meta[r["graph"]] = (int(r["n"]), int(r["nnz"]), int(r["L"]))
    return rows, meta


def stat(rows, key, col, fn):
    return fn([r[col] for r in rows[key]])


def main():
    if not os.path.exists(CSV):
        sys.exit(f"{CSV} not found: run scripts/bench.sh first")
    rows, meta = load()
    graphs = list(meta)
    os.makedirs("figures", exist_ok=True)
    med = lambda key, col: stat(rows, key, col, np.median)
    lo = lambda key, col: stat(rows, key, col, np.min)
    hi = lambda key, col: stat(rows, key, col, np.max)
    threads = sorted({k[2] for k in rows if k[1] != "seq"})

    # ---- summary table
    with open("results/summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["graph", "n", "nnz", "version", "threads", "reps"] + [c + "_median_s" for c in ALL] +
                   ["total_speedup_vs_seq", "efficiency"])
        for g in graphs:
            ts = med((g, "seq", 1), "total")
            for ver in ["seq"] + VERSIONS:
                for p in ([1] if ver == "seq" else threads):
                    key = (g, ver, p)
                    if key not in rows:
                        continue
                    t = med(key, "total")
                    w.writerow([g, meta[g][0], meta[g][1], ver, p, len(rows[key])] +
                               [f"{med(key, c):.6f}" for c in ALL] + [f"{ts / t:.2f}", f"{ts / t / p:.2f}"])
    print("wrote results/summary.csv")
    print(f"{'graph':16s} {'version':9s} " + " ".join(f"p={p:<4d}" for p in threads) + "   (total speedup vs sequential)")
    for g in graphs:
        ts = med((g, "seq", 1), "total")
        for ver in VERSIONS:
            print(f"{g:16s} {ver:9s} " + " ".join(f"{ts / med((g, ver, p), 'total'):<6.2f}" for p in threads if (g, ver, p) in rows))

    # ---- figure 1: total speedup vs p
    fig, axes = plt.subplots(1, len(graphs), figsize=(5 * len(graphs), 4.2), squeeze=False)
    for ax, g in zip(axes[0], graphs):
        ts = med((g, "seq", 1), "total")
        ax.plot(threads, threads, "k--", lw=1, label="ideal")
        for ver in VERSIONS:
            ps = [p for p in threads if (g, ver, p) in rows]
            y = [ts / med((g, ver, p), "total") for p in ps]
            yl = [ts / hi((g, ver, p), "total") for p in ps]
            yh = [ts / lo((g, ver, p), "total") for p in ps]
            name, mk, col = STYLE[ver]
            ax.errorbar(ps, y, yerr=[np.array(y) - yl, np.array(yh) - y], marker=mk, color=col, label=name, capsize=2)
        ax.set_title(f"{g}\nn={meta[g][0]:,}, nnz={meta[g][1]:,}", fontsize=10)
        ax.set_xlabel("threads p"); ax.set_ylabel("speedup of the whole gradient"); ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig("figures/total_speedup.png", dpi=140); plt.close(fig)

    # ---- figure 2: speedup of every phase, one figure per graph
    for g in graphs:
        fig, axes = plt.subplots(1, len(PHASES), figsize=(4 * len(PHASES), 3.8), squeeze=False)
        for ax, ph in zip(axes[0], PHASES):
            ts = med((g, "seq", 1), ph)
            ax.plot(threads, threads, "k--", lw=1)
            for ver in VERSIONS:
                ps = [p for p in threads if (g, ver, p) in rows]
                y = [ts / med((g, ver, p), ph) for p in ps]
                name, mk, col = STYLE[ver]
                ax.plot(ps, y, marker=mk, color=col, label=name)
            ax.axhline(1.0, color="gray", lw=.8, ls=":")
            ax.set_title(f"{ph} (sequential {ts * 1000:.2f} ms)", fontsize=10)
            ax.set_xlabel("threads p"); ax.grid(alpha=.3)
        axes[0][0].set_ylabel("speedup"); axes[0][0].legend(fontsize=8)
        fig.suptitle(g); fig.tight_layout()
        fig.savefig(f"figures/phase_speedup_{g}.png", dpi=140); plt.close(fig)

    # ---- figure 3: sequential time of each phase across the graphs
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (idx, xl) in zip(axes, [(0, "nodes n"), (1, "nonzeros nnz (2 x edges)")]):
        xs = [meta[g][idx] for g in graphs]
        order = np.argsort(xs)
        for ph in PHASES:
            y = [med((graphs[i], "seq", 1), ph) for i in order]
            ax.plot([xs[i] for i in order], y, marker="o", label=ph)
        for i in order:
            ax.annotate(graphs[i], (xs[i], 1e-4), fontsize=7, rotation=90, va="bottom")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(xl); ax.set_ylabel("sequential time (s)"); ax.grid(alpha=.3, which="both")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig("figures/graph_scaling.png", dpi=140); plt.close(fig)
    print("wrote figures/total_speedup.png, figures/phase_speedup_<graph>.png, figures/graph_scaling.png")


if __name__ == "__main__":
    main()
