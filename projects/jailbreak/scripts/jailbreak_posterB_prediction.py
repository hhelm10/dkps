"""Poster B: prediction. Left: MAE vs probe budget (+-1 SEM). Right: precision-recall at m=10.

Helivan Blues (hv_style), keyword judge, rendered ~7 in wide with stock hv_style.SIZES; no suptitles.
Run:  python scripts/jailbreak_posterB_prediction.py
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
    d = json.load(open("data/prediction_kw.json"))
    B = d["budgets"]
    mae, sem = d["mae_mean"], d["mae_sem"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(W, W / 2), gridspec_kw={"wspace": 0.32})
    for k, lab, role in [m for m in METHODS if m[0] in SHOW]:
        y = np.array([mae[str(b)][k] for b in B])
        e = np.array([sem[str(b)][k] for b in B])
        ax.plot(B, y, label=lab, **R[role])
        ax.fill_between(B, y - e, y + e, color=R[role]["color"], alpha=0.18, lw=0)
    pop = np.mean([mae[str(b)]["population_mean"] for b in B])
    fam = np.mean([mae[str(b)]["family"] for b in B])
    if SHOW_POP_MEAN:
        ax.axhline(pop, color=hv_style.REFLINE, ls=":", lw=1.8, label="Population mean")
    ax.axhline(fam, color=hv_style.INK_MUTE, ls=":", lw=1.8, label="Same-provider mean")
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 20, 100])
    ax.set_xticklabels(["1", "5", "20", "100"])
    ax.minorticks_off()
    ax.set_xlabel("Probes per model, m")
    ax.set_ylabel("Error (MAE)")
    ax.set_ylim(0, 0.42)
    style_axes(ax)

    pr = d["pr"]["10"]
    for k, lab, role in [m for m in METHODS if m[0] in SHOW]:
        ax2.plot(pr[k]["recall"], pr[k]["precision"], **R[role])
    ax2.axhline(d["prevalence"], color=hv_style.REFLINE, ls=":", lw=1.8)
    ax2.set_xlim(0, 1.02)
    ax2.set_ylim(0, 1.02)
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.text(0.04, 0.06, "m = 10", transform=ax2.transAxes, fontsize=SZ["annot"], color=hv_style.INK_MUTE)
    style_axes(ax2)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=len(h), fontsize=SZ["legend"] - 4,
               handlelength=2.6, columnspacing=1.2)
    C.save_artifact(fig, "jailbreak_posterB_prediction", pad=0.05)


if __name__ == "__main__":
    main()
