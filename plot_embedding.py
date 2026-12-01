#!/usr/bin/env python3
"""Draw embeddings saved by ./embed, side by side, colored by label.
Usage: python3 plot_embedding.py out.png results/a.bin results/b.bin ...
Each file is titled with its name, u, theta and number of iterations.
Label 0 is drawn light gray if --gray0 is given (com-Amazon: 0 = no community)."""
import colorsys
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    with open(path, "rb") as f:
        n, iters = np.fromfile(f, dtype=np.int64, count=2)
        u, theta = np.fromfile(f, dtype=np.float64, count=2)
        Y = np.fromfile(f, dtype=np.float64, count=2 * n).reshape(n, 2)
        label = np.fromfile(f, dtype=np.int64, count=n)
    return int(n), int(iters), u, theta, Y, label


def colors(label):
    # golden-ratio hues: neighbouring labels get very different colors
    cache = {}
    out = np.empty((len(label), 3))
    for k in np.unique(label):
        h = (k * 0.6180339887) % 1.0
        cache[k] = colorsys.hsv_to_rgb(h, 0.75, 0.9)
    for k, c in cache.items():
        out[label == k] = c
    return out


def main():
    args = [a for a in sys.argv[1:] if a != "--gray0"]
    gray0 = "--gray0" in sys.argv
    if len(args) < 2:
        sys.exit(__doc__)
    out, files = args[0], args[1:]
    cols = min(len(files), 3)
    rows = (len(files) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 6 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, path in zip(axes.ravel(), files):
        n, iters, u, theta, Y, label = load(path)
        size = max(0.3, min(6.0, 8000.0 / n))
        if np.all(label == 0):
            ax.scatter(Y[:, 0], Y[:, 1], s=size, c="#3b6fb6", linewidths=0, rasterized=True)
        else:
            c = colors(label)
            if gray0:
                z = label == 0
                ax.scatter(Y[z, 0], Y[z, 1], s=size, c="#cccccc", linewidths=0, rasterized=True)
                ax.scatter(Y[~z, 0], Y[~z, 1], s=size * 2, c=c[~z], linewidths=0, rasterized=True)
            else:
                ax.scatter(Y[:, 0], Y[:, 1], s=size, c=c, linewidths=0, rasterized=True)
        name = os.path.basename(path).replace(".bin", "")
        ax.set_title(f"{name}\nu={u:g}, theta={theta:g}, {iters} iterations", fontsize=10)
        ax.set_aspect("equal")
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.9, wspace=0.05, hspace=0.18)
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main()
