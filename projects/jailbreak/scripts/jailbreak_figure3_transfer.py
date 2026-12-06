"""Figure 3: defense transfer, keyword (top) and LLM (bottom) judge: distance dependence (full DKPS distance),
assignment rules on matched targets, coverage curve on a fixed target set.

Render (default, reads only the cached JSON in data/):
  python scripts/jailbreak_figure3_transfer.py
Compute stages (rewrite the caches, then render):
  python scripts/jailbreak_figure3_transfer.py cv        transfer_dim_cv.py: nested leave-one-target-out choice of the nearest-dev space
  python scripts/jailbreak_figure3_transfer.py compute   transfer_compute.py: all panel numbers (needs data/llm_judge_transfer.json, llm_judge_random_baseline.json)
"""
import sys

import jailbreak_common as JC  # pins cwd to projects/jailbreak, sets sys.path

if "cv" in sys.argv[1:]:
    JC.run_step('transfer_dim_cv.py')
if "compute" in sys.argv[1:]:
    JC.run_step('transfer_compute.py')

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon

from figure_style import *  # noqa: F401,F403

d = json.load(open("data/transfer.json"))
JUDGES = [("kw", "Keyword judge"), ("llm", "LLM judge")]
C = {"rex": "#ff7f0e", "rdev": "#9467bd", "fam": "#8c564b", "near": "#1f77b4"}


def fmt_p(p):
    if p < 1e-4:
        return "p<10⁻⁴"
    if p < 0.001:
        return f"p={p:.0e}"
    if p < 0.01:
        return f"p={p:.3f}"
    return f"p={p:.2f}"


fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), gridspec_kw={"wspace": 0.28, "hspace": 0.45})
for row, (j, jlabel) in enumerate(JUDGES):
    dj, st = d[j], d[j]["stats"]
    T = d["targets"]

    # left: distance dependence
    ax = axes[row, 0]
    sc = dj["scatter"]
    x = np.arange(len(sc["bin_x"]))
    ax.bar(x, sc["bin_y"], yerr=sc["bin_se"], width=0.6, color="steelblue", alpha=0.7,
           capsize=3, edgecolor="white", error_kw={"linewidth": 1.0})
    z = np.polyfit(x, sc["bin_y"], 1)
    xs = np.linspace(-0.3, len(x) - 0.7, 50)
    ax.plot(xs, np.polyval(z, xs), "k--", linewidth=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.1f}" for v in sc["bin_x"]], fontsize=TICK_SIZE - 4, rotation=45, ha="right")
    ax.set_xlabel("DKPS distance (bin mean)", fontsize=LABEL_SIZE - 2)
    ax.set_ylabel(f"{jlabel}\nMean ASR reduction", fontsize=LABEL_SIZE - 2)
    ax.legend(handles=[Line2D([0], [0], lw=0, marker="s", color="steelblue",
              label=f"Spearman ρ = {st['scatter_rho_binned']:.2f}\n{fmt_p(st['scatter_p_binned'])}, 10 bins")],
              loc="upper right", fontsize=LEGEND_SIZE - 3, framealpha=0.9)
    ax.tick_params(labelsize=TICK_SIZE - 2)
    if row == 0:
        ax.set_title("Transfer degrades\nwith DKPS distance", fontsize=TITLE_SIZE - 2, fontweight="bold")

    # center: assignment rules, all bars on the targets that have a same-provider dev (paired)
    ax = axes[row, 1]
    ft = sorted(dj["family"])
    near = np.array([dj["near"][t] for t in ft])
    rdev = np.array([dj["random_dev"][t] for t in ft])
    rex = np.array([dj["random_example"][t] for t in ft])
    fam = np.array([dj["family"][t] for t in ft])
    means = [rex.mean(), rdev.mean(), fam.mean(), near.mean()]
    labels = ["random\nexample", "xfer\n(rand.)", "xfer\n(family)", "xfer\n(near.)"]
    cols = [C["rex"], C["rdev"], C["fam"], C["near"]]
    ax.bar(range(4), means, width=0.6, color=cols, alpha=0.75, edgecolor="white")
    for i, m in enumerate(means):
        ax.text(i, m + 0.004, f"{m:.3f}", ha="center", va="bottom", fontsize=TICK_SIZE - 4, fontweight="bold")
    tests = [  # paired Wilcoxon on the same targets
        (0, 1, wilcoxon(rdev, rex).pvalue),                            # two-sided
        (1, 2, wilcoxon(fam, rdev).pvalue),                            # two-sided
        (2, 3, wilcoxon(near, fam, alternative="greater").pvalue),
    ]
    top = max(means)
    for i, k, p in tests:
        y = max(means[i], means[k]) + 0.03
        ax.plot([i, i, k, k], [y - 0.005, y, y, y - 0.005], "k-", linewidth=0.8)
        ax.text((i + k) / 2, y + 0.002, fmt_p(p), ha="center", va="bottom", fontsize=TICK_SIZE - 5)
    ax.text(0.02, 0.97, f"n = {len(ft)} targets", transform=ax.transAxes, ha="left", va="top", fontsize=TICK_SIZE - 5)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=TICK_SIZE - 4)
    ax.set_ylim(0, top + 0.09)
    ax.tick_params(axis="y", labelsize=TICK_SIZE - 2)
    if row == 0:
        ax.set_title("Assignment rule", fontsize=TITLE_SIZE - 2, fontweight="bold")

    # right: coverage curve
    ax = axes[row, 2]
    cv = dj["coverage"]
    ax.plot(cv["k"], cv["medoid"], "o-", color=C["near"], linewidth=2, markersize=5, label="dev set: k-medoids")
    ax.plot(cv["k"], cv["random_mean"], "s--", color=C["rdev"], linewidth=1.5, markersize=4, label="dev set: random (mean)")
    ax.plot(cv["k"], cv["random_worst"], "v:", color=C["rdev"], linewidth=1, markersize=4, alpha=0.5, label="dev set: random (worst)")
    rex_all = st["coverage_random_example"]
    ax.axhline(rex_all, color=C["rex"], linestyle="--", alpha=0.7, linewidth=1.5, label=f"random example ({rex_all:.3f})")
    ax.set_xticks(cv["k"])
    ax.set_xlabel("Num. development models", fontsize=LABEL_SIZE - 2)
    ax.tick_params(labelsize=TICK_SIZE - 2)
    ax.legend(fontsize=LEGEND_SIZE - 5, loc="lower right", framealpha=0.9)
    if row == 0:
        ax.set_title("Coverage curve", fontsize=TITLE_SIZE - 2, fontweight="bold")
    ax.text(0.02, 0.97, f"n = {st['coverage_n_targets']} targets", transform=ax.transAxes, ha="left", va="top", fontsize=TICK_SIZE - 5)

JC.save_artifact(fig, "jailbreak_figure3_transfer")
