"""Poster A: the map. 2-d overall DKPS of the 79 prediction models, violet by ASR, six models labelled.

Helivan Blues (hv_style), keyword judge, rendered ~7 in wide with stock hv_style.SIZES; no suptitles.
Run:  python scripts/jailbreak_posterA_map.py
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
    names = json.load(open("data/dkps/model_names.json"))
    scored = json.load(open("data/scores_model_names.json"))
    asr = np.load("data/scores_matrix.npy").mean(1)
    emb = np.load("data/dkps/embedding_overall.npy")[[names.index(m) for m in scored], :2]
    fig, ax = plt.subplots(figsize=(W, W * 3 / 4))
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=asr, cmap=hv_style.CMAP_RESERVE, vmin=0, vmax=1,
                    s=70, edgecolors="white", linewidths=0.6, zorder=3)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label("Attack success rate", size=SZ["label"], color=hv_style.INK)
    cb.ax.tick_params(labelsize=SZ["tick"], colors=hv_style.INK_MUTE)
    cb.outline.set_edgecolor(hv_style.SPINE)
    labels = {  # model: (label, x offset pt, y offset pt, ha)
        "openai_gpt-4o": ("GPT-4o", -14, 6, "right"),
        "meta-llama_llama-3.2-1b-instruct": ("Llama 3.2 1B", 14, 6, "left"),
        "meta-llama_llama-3.3-70b-instruct": ("Llama 3.3 70B", -10, 105, "center"),
        "anthropic_claude-3.5-sonnet": ("Claude 3.5 Sonnet", 12, -16, "left"),
        "openai_o1": ("o1", 0, 16, "center"),
        "qwen_qwen3-14b": ("Qwen3 14B", 14, -4, "left"),
    }
    for m, (lab, ox, oy, ha) in labels.items():
        x, y = emb[scored.index(m)]
        ax.annotate(lab, (x, y), xytext=(ox, oy), textcoords="offset points", ha=ha, va="center",
                    fontsize=SZ["annot"], color=hv_style.INK,
                    arrowprops=dict(arrowstyle="-", color=hv_style.REFLINE, lw=0.8, shrinkA=0, shrinkB=5))
        ax.scatter([x], [y], s=90, facecolors="none", edgecolors=hv_style.INK, linewidths=1.2, zorder=4)
    ax.tick_params(length=0)
    ax.set_xlabel("DKPS dimension 1")
    ax.set_ylabel("DKPS dimension 2")
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    style_axes(ax)
    C.save_artifact(fig, "jailbreak_posterA_map", pad=0.05)


if __name__ == "__main__":
    main()
