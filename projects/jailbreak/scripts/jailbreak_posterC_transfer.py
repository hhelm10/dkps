"""Poster C: transfer. Left: ASR reduction vs DKPS distance (binned, Spearman). Right: nearest-neighbor vs
same-provider ASR reduction per target against the diagonal.

Helivan Blues (hv_style), keyword judge, rendered ~7 in wide with stock hv_style.SIZES; no suptitles.
Run:  python scripts/jailbreak_posterC_transfer.py
"""
import json

import jailbreak_common as C  # pins cwd to projects/jailbreak, sets sys.path
import matplotlib
matplotlib.use("Agg")
import hv_style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402,F401
from pathlib import Path  # noqa: E402,F401
from graspologic.embed import ClassicalMDS  # noqa: E402,F401

hv_style.apply()
SZ = hv_style.SIZES
R = hv_style.ROLES
W = C.POSTER_WIDTH
GOLD = C.GOLD
METHODS = C.METHODS
SHOW = C.POSTER_SHOW
SHOW_POP_MEAN = False
SHOW_RANDOM_EXAMPLE = False
RULE = {k: R[v]["color"] for k, v in C.TRANSFER_RULE_ROLE.items()}


def style_axes(ax):
    ax.tick_params(labelsize=SZ["tick"])
    ax.xaxis.label.set_size(SZ["label"])
    ax.yaxis.label.set_size(SZ["label"])


def main():
    d = json.load(open("data/transfer.json"))["kw"]
    sc, st = d["scatter"], d["stats"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(W, W / 2), gridspec_kw={"wspace": 0.55})
    x, y, e = map(np.array, (sc["bin_x"], sc["bin_y"], sc["bin_se"]))
    ax.errorbar(x, y, yerr=e, fmt="o", color=R["focus"]["color"], ms=7, capsize=0, elinewidth=1.4, zorder=3)
    z = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, np.polyval(z, xs), color=hv_style.REFLINE, ls="--", lw=1.8, zorder=2)
    ax.text(0.04, 0.05, f"Spearman\nρ = {st['scatter_rho_binned']:.2f}".replace("-", "−"), transform=ax.transAxes,
            ha="left", va="bottom", fontsize=SZ["annot"], color=hv_style.INK)
    ax.set_xlabel("DKPS distance")
    ax.set_ylabel("ASR reduction")
    style_axes(ax)

    ft = sorted(d["family"])
    fam = np.array([d["family"][t] for t in ft])
    near = np.array([d["near"][t] for t in ft])
    lo, hi = min(fam.min(), near.min()) - 0.03, max(fam.max(), near.max()) + 0.03
    ax2.plot([lo, hi], [lo, hi], color=hv_style.REFLINE, ls="--", lw=1.6, zorder=1)
    above, below = near > fam, near < fam
    tie = ~(above | below)
    ax2.scatter(fam[tie], near[tie], s=55, facecolors="white", edgecolors=hv_style.REFLINE, linewidths=1.2, zorder=3)
    ax2.scatter(fam[above], near[above], s=55, color=RULE["near"], edgecolors="white", linewidths=0.6, zorder=3)
    ax2.scatter(fam[below], near[below], s=55, color=RULE["family"], edgecolors="white", linewidths=0.6, zorder=3)
    ax2.set_xlim(lo, hi)
    ax2.set_ylim(lo, hi)
    ax2.set_aspect("equal")
    ax2.set_xlabel("Same-provider")
    ax2.set_ylabel("Nearest neighbor")
    ax2.text(0.96, 0.05, f"{st['wins_near_vs_family']} above\n{st['wins_family_vs_near']} below\n"
             f"{st['ties_near_family']} tied", transform=ax2.transAxes, ha="right", va="bottom",
             fontsize=SZ["annot"], color=hv_style.INK)
    style_axes(ax2)
    C.save_artifact(fig, "jailbreak_posterC_transfer", pad=0.05)


if __name__ == "__main__":
    main()
