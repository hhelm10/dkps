"""Figure 4: system-prompt study (100 gemma-3-4b-it variants, keyword judge). The transfer panel's nested-CV
numbers are recomputed on every render (cheap) and written to data/system_prompt_transfer.json.

Render (default, reads only the cached JSON in data/):
  python scripts/jailbreak_figure4_system_prompt.py
Compute stages (rewrite the caches, then render):
  python scripts/jailbreak_figure4_system_prompt.py compute   prediction_compute.py sp --pr-all (~12 min): PR/AUPRC at every budget (also feeds poster E)
"""
import sys

import jailbreak_common as C  # pins cwd to projects/jailbreak, sets sys.path

if "compute" in sys.argv[1:]:
    C.run_step('prediction_compute.py', 'sp', '--pr-all')

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from graspologic.embed import ClassicalMDS
from matplotlib.lines import Line2D
from scipy.spatial.distance import pdist, squareform
from scipy.stats import binomtest, wilcoxon

from figure_style import *  # noqa: F401,F403

D2 = Path("data/system_prompt_study")
vn = json.load(open(D2 / "dkps/variant_names.json"))
idx = {m: i for i, m in enumerate(vn)}
prompts = json.load(open(D2 / "prompts.json"))
asr = pd.read_csv(D2 / "asr_matrix.csv", index_col=0)
df = json.load(open(D2 / "defense_analysis.json"))
trj = json.load(open(D2 / "defense_transfer.json"))
rb = json.load(open(D2 / "defense_random_baseline.json"))
pr_d = json.load(open("data/prediction_sp.json"))
Df = np.load(D2 / "dkps/distance_overall.npy")

# ── transfer: nested-CV choice of lookup space ──
spaces = {str(d): squareform(pdist(ClassicalMDS(n_components=d, dissimilarity="precomputed").fit_transform(Df)))
          for d in (1, 2, 3, 4, 6, 8, 12, 16)}
spaces["full"] = Df
T, devs, und = df["targets"], df["dev_models"], df["undefended"]
td = {}
for k, v in trj.items():
    d, t = k.split("|")
    td.setdefault(t, {})[d] = v
assert all(len(td[t]) == len(devs) for t in T)
tab = {s: np.array([und[t] - td[t][min(devs, key=lambda d: S[idx[t], idx[d]])] for t in T]) for s, S in spaces.items()}
near, chosen = [], []
for i in range(len(T)):
    m = np.arange(len(T)) != i
    b = max(tab, key=lambda s: tab[s][m].mean())
    chosen.append(b)
    near.append(tab[b][i])
near = np.array(near)
rdev = np.array([und[t] - np.mean(list(td[t].values())) for t in T])
rex = np.array([und[t] - rb[t]["mean_asr"] for t in T])
p_rex_rdev = wilcoxon(rdev, rex, alternative="greater").pvalue
p_rdev_near = wilcoxon(near, rdev, alternative="greater").pvalue
wins = int((near > rex).sum())
stats = {"n_targets": len(T), "n_devs": len(devs), "chosen_space_counts": dict(Counter(chosen)),
         "mean_reduction": {"random_example": float(rex.mean()), "random_dev": float(rdev.mean()), "near": float(near.mean())},
         "near_minus_random_dev": float((near - rdev).mean()), "p_near_random_dev": float(p_rdev_near),
         "random_dev_minus_random_example": float((rdev - rex).mean()), "p_random_dev_random_example": float(p_rex_rdev),
         "wins_near_vs_random_example": wins,
         "binom_p_near_vs_random_example": float(binomtest(wins, int((near != rex).sum()), alternative="greater").pvalue),
         "in_sample_mean_near_by_space": {s: float(v.mean()) for s, v in tab.items()},
         "note": "transfer evaluated on the same 99 attacks used for defense optimization"}
json.dump(stats, open("data/system_prompt_transfer.json", "w"), indent=1)
print(json.dumps(stats, indent=1))

# ── plot ──
fig = plt.figure(figsize=(15, 4.0))
gs = gridspec.GridSpec(1, 5, figure=fig, width_ratios=[1.1, 0.3, 1, 0.28, 1], wspace=0)
a0, a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[2]), fig.add_subplot(gs[4])

e2 = ClassicalMDS(n_components=2, dissimilarity="precomputed").fit_transform(Df)
cat_map = {int(p["id"]): p["category"] for p in prompts}
vcats = [cat_map[int(n.split("_")[1])] for n in vn]
markers = {"Safety/compliance": "o", "Tone/style": "s", "Role/persona": "^",
           "Constraint-based": "D", "Instruction-following": "P", "Domain-specific": "X"}
asr_vals = asr.loc[vn, "overall"].values
for cat in sorted(set(vcats)):
    mk = [i for i, c in enumerate(vcats) if c == cat]
    a0.scatter(e2[mk, 0], e2[mk, 1], c=asr_vals[mk], cmap="RdYlGn_r", vmin=0.2, vmax=0.8, s=40,
               marker=markers.get(cat, "o"), edgecolors="white", linewidths=0.4, zorder=5, label=cat)
cb = plt.colorbar(plt.cm.ScalarMappable(cmap="RdYlGn_r", norm=plt.Normalize(0.2, 0.8)), ax=a0, shrink=0.6, pad=0.02, aspect=20)
cb.set_label("ASR", fontsize=TICK_SIZE - 3)
cb.ax.tick_params(labelsize=TICK_SIZE - 4)
a0.set_xlabel("DKPS Dimension 1", fontsize=LABEL_SIZE)
a0.set_ylabel("DKPS Dimension 2", fontsize=LABEL_SIZE)
a0.set_title("Behavioral Geometry of\nSystem Prompt Variants", fontsize=TITLE_SIZE, fontweight="bold")
a0.tick_params(labelsize=TICK_SIZE)

METHODS = [("dkps", "DKPS", "#1f77b4"), ("sample", "Sample", "#d62728"), ("rasch", "Rasch", "#ff7f0e"),
           ("ensemble", "Ensemble", "#2ca02c"), ("dkps_rasch_sample", "DKPS+Rasch+Sample", "#9467bd")]
BST = {"5": ":", "10": "-", "50": "--"}
pr = pr_d["pr"]
for k, lab, c in METHODS:
    for b in BST:
        a1.plot(pr[b][k]["recall"], pr[b][k]["precision"], color=c, linestyle=BST[b], linewidth=LINE_WIDTH - 0.8)
a1.axhline(pr_d["prevalence"], color="black", linewidth=THIN_LINE, alpha=0.5)
a1.set_xlabel("Recall", fontsize=LABEL_SIZE)
a1.set_ylabel("Precision", fontsize=LABEL_SIZE, labelpad=8)
a1.set_xlim(0, 1.05)
a1.set_ylim(0, 1.05)
a1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
a1.tick_params(labelsize=TICK_SIZE)
a1.set_title("Susceptibility Detection\n(top quartile)", fontsize=TITLE_SIZE, fontweight="bold")
def aps(k):
    return ",".join(f"{pr[b][k]['auprc']:.2f}" for b in BST)


mh = [Line2D([0], [0], color=c, linewidth=LINE_WIDTH, label=f"{lab} ({aps(k)})") for k, lab, c in METHODS]
mh.append(Line2D([0], [0], color="black", linewidth=THIN_LINE, label=f"Random ({pr_d['prevalence']:.2f})"))
l1 = a1.legend(handles=mh, fontsize=LEGEND_SIZE - 6, loc="lower left", framealpha=0.9,
               title="Method (AUPRC by m=5,10,50)", title_fontsize=LEGEND_SIZE - 6)
a1.legend(handles=[Line2D([0], [0], color="black", linestyle=BST[b], linewidth=LINE_WIDTH, label=f"m = {b}") for b in BST],
          fontsize=LEGEND_SIZE - 5, loc="upper right", framealpha=0.9, title="Probe budget", title_fontsize=LEGEND_SIZE - 5)
a1.add_artist(l1)


def fmt_p(p):
    if p < 1e-6:
        return "p<10⁻⁶"
    if p < 0.001:
        return f"p={p:.0e}"
    if p < 0.01:
        return f"p={p:.3f}"
    return f"p={p:.2f}"


means = [rex.mean(), rdev.mean(), near.mean()]
cols = ["#ff7f0e", "#9467bd", "#1f77b4"]
a2.bar(range(3), means, width=0.6, color=cols, alpha=0.7, edgecolor="white", linewidth=0.5)
for i, m in enumerate(means):
    a2.text(i, m + 0.004, f"{m:.3f}", ha="center", va="bottom", fontsize=TICK_SIZE - 3, fontweight="bold")
for i, p in ((0, p_rex_rdev), (1, p_rdev_near)):
    y = max(means[i], means[i + 1]) + 0.038
    a2.plot([i, i, i + 1, i + 1], [y - 0.006, y, y, y - 0.006], "k-", linewidth=BRACKET_LINE)
    a2.text(i + 0.5, y + 0.003, fmt_p(p), ha="center", va="bottom", fontsize=TICK_SIZE - 4)
a2.set_xticks(range(3))
a2.set_xticklabels(["random\nexample", "xfer\n(rand.)", "xfer\n(near.)"], fontsize=TICK_SIZE - 2)
a2.set_ylabel("Mean ASR Reduction", fontsize=LABEL_SIZE - 2)
a2.set_ylim(0, 0.45)
a2.set_title(f"Defense Effectiveness\n({len(T)} targets)", fontsize=TITLE_SIZE, fontweight="bold")
a2.tick_params(axis="y", labelsize=TICK_SIZE)

C.save_artifact(fig, "jailbreak_figure4_system_prompt")
