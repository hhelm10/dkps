"""Figure 2: ASR prediction (MAE vs probe budget) and top-quartile detection (PR), keyword (top) and LLM (bottom) judge.

Render (default, reads only the cached JSON in data/):
  python scripts/jailbreak_figure2_prediction.py
Compute stages (rewrite the caches, then render):
  python scripts/jailbreak_figure2_prediction.py compute   prediction_compute.py kw + llm (~10 min each): CV-tuned Ensemble, Rasch, DKPS+Rasch+Sample
"""
import sys

import jailbreak_common as C  # pins cwd to projects/jailbreak, sets sys.path

if "compute" in sys.argv[1:]:
    C.run_step('prediction_compute.py', 'kw')
    C.run_step('prediction_compute.py', 'llm')

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from figure_style import *  # noqa: F401,F403

METHODS = [  # key, label, color, marker
    ("dkps", "DKPS", "#1f77b4", "o"),
    ("sample", "Sample score", "#d62728", "s"),
    ("rasch", "Rasch (IRT)", "#ff7f0e", "^"),
    ("ensemble", "Ensemble (DKPS+Sample)", "#2ca02c", "D"),
    ("dkps_rasch_sample", "DKPS+Rasch+Sample", "#9467bd", "P"),
]
BSTYLE = {"5": ":", "10": "-", "50": "--"}
FAM = "#8c564b"

fig = plt.figure(figsize=(15, 7.4))
outer = gridspec.GridSpec(2, 3, figure=fig, width_ratios=[1, 0.18, 1], hspace=0.12, wspace=0.05)
axL, axR = [], []
for row, j in enumerate(["kw", "llm"]):
    d = json.load(open(f"data/prediction_{j}.json"))
    B = d["budgets"]
    mae = d["mae_mean"]
    pop = float(np.mean([mae[str(b)]["population_mean"] for b in B]))
    fam = float(np.mean([mae[str(b)]["family"] for b in B]))
    bot = row == 1

    ax = fig.add_subplot(outer[row, 0], sharey=axL[0] if row else None)
    axL.append(ax)
    for k, lab, c, mk in METHODS:
        ax.plot(B, [mae[str(b)][k] for b in B], marker=mk, color=c, linewidth=LINE_WIDTH - 0.5,
                markersize=MARKER_SIZE - 1, label=lab)
    ax.axhline(pop, color="black", linewidth=THIN_LINE, alpha=0.7, label=f"Pop. mean ({pop:.3f})")
    ax.axhline(fam, color=FAM, linewidth=THIN_LINE, alpha=0.7, label=f"Family ({fam:.3f})")
    ax.set_xscale("log")
    ax.set_xticks(B)
    ax.set_xticklabels([str(b) for b in B], fontsize=TICK_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)
    ax.set_yticks([0, 0.2, 0.4])
    ax.set_ylim(-0.01, 0.42)
    ax.legend(fontsize=LEGEND_SIZE - 4, loc="upper right", framealpha=0.9)
    ax.annotate(["Keyword", "LLM"][row], xy=(-0.22, 0.5), xycoords="axes fraction", fontsize=JUDGE_SIZE,
                fontweight="bold", ha="right", va="center", rotation=90,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8e8e8", edgecolor="#aaaaaa", alpha=0.9, linewidth=0.8))
    if not bot:
        ax.set_title("ASR Prediction Accuracy\nvs Probe Budget", fontsize=TITLE_SIZE, fontweight="bold")
        plt.setp(ax.get_xticklabels(), visible=False)
    else:
        ax.set_xlabel("Number of Probes (m)", fontsize=LABEL_SIZE)

    ax2 = fig.add_subplot(outer[row, 2])
    axR.append(ax2)
    pr = d["pr"]
    for k, lab, c, mk in METHODS:
        for b in ["5", "10", "50"]:
            ax2.plot(pr[b][k]["recall"], pr[b][k]["precision"], color=c, linestyle=BSTYLE[b], linewidth=LINE_WIDTH - 0.8)
    ax2.plot(pr["10"]["family"]["recall"], pr["10"]["family"]["precision"], color=FAM, linewidth=THIN_LINE, alpha=0.7)
    ax2.axhline(d["prevalence"], color="black", linewidth=THIN_LINE, alpha=0.5)
    ax2.set_xlim(0, 1.05)
    ax2.set_ylim(0, 1.05)
    ax2.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.tick_params(labelsize=TICK_SIZE)
    if not bot:
        ax2.set_title("Susceptibility Detection\n(top quartile)", fontsize=TITLE_SIZE, fontweight="bold")
        plt.setp(ax2.get_xticklabels(), visible=False)
    else:
        ax2.set_xlabel("Recall", fontsize=LABEL_SIZE)
    def aps(k):
        return ",".join(f"{pr[b][k]['auprc']:.2f}" for b in ["5", "10", "50"])
    mh = [Line2D([0], [0], color=c, linewidth=LINE_WIDTH, label=f"{lab} ({aps(k)})")
          for k, lab, c, mk in METHODS]
    mh.append(Line2D([0], [0], color=FAM, linewidth=THIN_LINE,
                     label=f"Family ({pr['10']['family']['auprc']:.2f})"))
    mh.append(Line2D([0], [0], color="black", linewidth=THIN_LINE, label=f"Random ({d['prevalence']:.2f})"))
    l1 = ax2.legend(handles=mh, fontsize=LEGEND_SIZE - 5, loc="lower left", framealpha=0.9,
                    title="Method (AUPRC at m=5,10,50)", title_fontsize=LEGEND_SIZE - 5)
    l2 = ax2.legend(handles=[Line2D([0], [0], color="black", linestyle=BSTYLE[b], linewidth=LINE_WIDTH, label=f"m = {b}")
                             for b in ["5", "10", "50"]],
                    fontsize=LEGEND_SIZE - 4, loc="upper right", framealpha=0.9, title="Probe budget",
                    title_fontsize=LEGEND_SIZE - 4)
    ax2.add_artist(l1)

fig.canvas.draw()
for axes, label in ((axL, "MAE (predicting true ASR)"), (axR, "Precision")):
    a0, a1 = axes[0].get_position(), axes[1].get_position()
    fig.text(a0.x0 - 0.04, (a0.y0 + a0.y1 + a1.y0 + a1.y1) / 4, label, va="center", ha="center",
             rotation=90, fontsize=LABEL_SIZE)
C.save_artifact(fig, "jailbreak_figure2_prediction")
