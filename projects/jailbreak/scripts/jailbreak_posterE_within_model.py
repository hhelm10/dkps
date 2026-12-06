"""Poster E: within-model (100 gemma-3-4b-it system prompts). Left: 2-d DKPS, violet by ASR.
Right: detection AUPRC vs m (needs data/prediction_sp.json from `jailbreak_figure4_system_prompt.py compute`).

Helivan Blues (hv_style), keyword judge, rendered ~7 in wide with stock hv_style.SIZES; no suptitles.
Run:  python scripts/jailbreak_posterE_within_model.py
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
    D2 = Path("data/system_prompt_study")
    vn = json.load(open(D2 / "dkps/variant_names.json"))
    Df = np.load(D2 / "dkps/distance_overall.npy")
    e2 = ClassicalMDS(n_components=2, dissimilarity="precomputed").fit_transform(Df)
    asr = pd.read_csv(D2 / "asr_matrix.csv", index_col=0).loc[vn, "overall"].values
    d = json.load(open("data/prediction_sp.json"))
    pr = d["pr"]
    B = sorted(int(b) for b in pr)
    assert len(B) > 3, "rerun: experiments/fig3_compute.py sp --pr-all"
    fig = plt.figure(figsize=(W, W / 2))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 0.05, 0.95, 1.1], wspace=0.08)
    ax, cax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[3])
    sc = ax.scatter(e2[:, 0], e2[:, 1], c=asr, cmap=hv_style.CMAP_RESERVE, vmin=0.2, vmax=0.8,
                    s=40, edgecolors="white", linewidths=0.5, zorder=3)
    cb = fig.colorbar(sc, cax=cax, ticks=[0.2, 0.5, 0.8])
    cb.set_label("ASR", size=SZ["label"] - 2, color=hv_style.INK)
    cb.ax.tick_params(labelsize=SZ["tick"] - 2, colors=hv_style.INK_MUTE)
    cb.outline.set_edgecolor(hv_style.SPINE)
    ax.set_xlabel("DKPS dimension 1")
    ax.set_ylabel("DKPS dimension 2")
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(length=0)
    ax.set_xlabel("DKPS dim. 1")
    ax.set_ylabel("DKPS dim. 2")
    style_axes(ax)
    for k, lab, role in [m for m in METHODS if m[0] in SHOW]:
        ax2.plot(B, [pr[str(b)][k]["auprc"] for b in B], label=lab, **R[role])
    ax2.axhline(d["prevalence"], color=hv_style.REFLINE, ls=":", lw=1.8)
    ax2.set_xscale("log")
    ax2.set_xticks([1, 5, 20, 100])
    ax2.set_xticklabels(["1", "5", "20", "100"])
    ax2.minorticks_off()
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("Probes, m")
    ax2.set_ylabel("AUPRC")
    style_axes(ax2)
    h, l = ax2.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=len(h), fontsize=SZ["legend"] - 4,
               handlelength=2.6, columnspacing=1.2)
    C.save_artifact(fig, "jailbreak_posterE_within_model", pad=0.05)


if __name__ == "__main__":
    main()
