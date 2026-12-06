"""Poster D: coverage. Mean ASR reduction vs development-set size K on the fixed 15-target set; plateau marked
(K=4 under the keyword judge); gold star = all 23 development models.

Helivan Blues (hv_style), keyword judge, rendered ~7 in wide with stock hv_style.SIZES; no suptitles.
Run:  python scripts/jailbreak_posterD_coverage.py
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
    cv = d["coverage"]
    all23 = json.load(open("data/candidates.json"))["kw"]["rules"]["xfer (near.)"]
    rex = d["stats"]["coverage_random_example"]
    K = np.array(cv["k"])
    fig, ax = plt.subplots(figsize=(W, W * 2 / 3))
    ax.plot(K, cv["random_mean"], marker="s", ms=6, color=RULE["random"], ls="--", lw=2.6, label="Random")
    ax.plot(K, cv["medoid"], marker="o", ms=7, label="k-medoids", **R["focus"])
    if SHOW_RANDOM_EXAMPLE:
        ax.axhline(rex, color=hv_style.REFLINE, ls=":", lw=1.8, label="Random example")
    KP = 4  # keyword-judge plateau on the fixed 15-target set (K=3 under the LLM judge)
    kp = cv["medoid"][KP - 1]
    ax.scatter([KP], [kp], s=170, facecolors="none", edgecolors=R["anchor"]["color"], linewidths=2.2, zorder=5)
    ax.annotate(f"plateau, K = {KP}", (KP, kp), xytext=(0, 14), textcoords="offset points", ha="center", va="bottom",
                fontsize=SZ["annot"], color=R["anchor"]["color"])
    xs = 12
    ax.scatter([xs], [all23], marker="*", s=420, color=GOLD, edgecolors=hv_style.INK, linewidths=0.8, zorder=5,
               label="All 23")
    ax.set_xticks(list(K) + [xs])
    ax.set_xticklabels([str(k) for k in K] + ["23"])
    ax.set_xlim(0.5, xs + 0.7)
    ax.set_xlabel("Development models, K")
    ax.set_ylabel("Mean ASR reduction")
    ax.set_yticks([0.22, 0.25, 0.28])
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=len(h), fontsize=SZ["legend"] - 4,
               columnspacing=1.0, handlelength=2.2)
    style_axes(ax)
    C.save_artifact(fig, "jailbreak_posterD_coverage", pad=0.05)


if __name__ == "__main__":
    main()
