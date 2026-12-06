"""Appendix D figure: mean ASR reduction of each optimized defense candidate vs the assignment rules,
both judges, all on one fixed target set (cheap: computes and renders in one pass, writes data/candidates.json).

Run (no stages):
  python scripts/jailbreak_appendixD_candidates.py
"""
import sys

import jailbreak_common as C  # pins cwd to projects/jailbreak, sets sys.path


import json
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist, squareform

from figure_style import *  # noqa: F401,F403

f4 = json.load(open("data/transfer.json"))
lj = json.load(open("data/llm_judge_transfer.json"))
rb = json.load(open("data/llm_judge_random_baseline.json"))
opt = json.load(open("data/defense_v2_optimization.json"))
names = json.load(open("data/dkps/model_names.json"))
idx = {m: i for i, m in enumerate(names)}
SPACE = {"kw": squareform(pdist(np.load("data/dkps/embedding_overall.npy")[:, :2])),  # CV choice, kw
         "llm": np.load("data/dkps/distance_overall.npy")}                            # CV choice, llm
T = f4["kw"]["coverage"]["targets"]
assert T == f4["llm"]["coverage"]["targets"]
cand_of = {d: opt[d]["overall_best"]["id"] for d in opt}
K3 = f4["medoid_sets"]["3"]

out = {"targets": T, "n_devs": len(opt), "n_candidates": len(set(cand_of.values()))}
for j in ("kw", "llm"):
    und = lj[f"{j}_undefended"]
    tr = {}
    for k, v in lj[f"{j}_transfer"].items():
        d, t = k.split("|")
        tr.setdefault(t, {})[d] = v
    for t in T:
        assert all(d in tr[t] for d in opt), t
    red = {t: {d: und[t] - tr[t][d] for d in opt} for t in T}
    cand = {}
    for c in sorted(set(cand_of.values())):
        devs = [d for d in opt if cand_of[d] == c]
        cand[c] = float(np.mean([np.mean([red[t][d] for d in devs]) for t in T]))
    near = lambda t, pool: red[t][min(pool, key=lambda d: SPACE[j][idx[t], idx[d]])]
    rules = {
        "random example": float(np.mean([und[t] - np.mean(rb[t][j]) for t in T])),
        "xfer (rand.)": float(np.mean([np.mean(list(red[t].values())) for t in T])),
        "xfer (near.)": float(np.mean([near(t, list(opt)) for t in T])),
        "xfer (near., K=3 medoids)": float(np.mean([near(t, K3) for t in T])),
    }
    vals = np.array(sorted(cand.values()))
    pct = {r: float((vals < v).mean() * 100) for r, v in rules.items()}
    out[j] = {"candidates": cand, "rules": rules, "percentile_among_candidates": pct,
              "best_candidate": max(cand, key=cand.get), "best_candidate_value": max(cand.values())}
    print(f"[{j}] n_targets={len(T)} candidates={len(cand)} best={max(cand.values()):.3f} median={np.median(vals):.3f}")
    for r, v in rules.items():
        print(f"    {r:28s} {v:.3f}  (beats {pct[r]:.0f}% of candidates)")
json.dump(out, open("data/candidates.json", "w"), indent=1)

fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"wspace": 0.18})
COL = {"random example": "#ff7f0e", "xfer (rand.)": "#9467bd", "xfer (near.)": "#1f77b4",
       "xfer (near., K=3 medoids)": "#17becf"}
for ax, (j, lab) in zip(axes, (("kw", "Keyword judge"), ("llm", "LLM judge"))):
    v = np.array(list(out[j]["candidates"].values()))
    ax.hist(v, bins=12, color="#cccccc", edgecolor="white")
    ax.plot(v, np.full(len(v), -0.15), "|", color="#555555", markersize=10)
    for r, x in out[j]["rules"].items():
        ax.axvline(x, color=COL[r], linewidth=2.2, linestyle="--" if "K=3" in r else "-",
                   label=f"{r} ({x:.3f})")
    ax.set_title(lab, fontsize=TITLE_SIZE - 4, fontweight="bold")
    ax.set_xlabel(f"Mean ASR reduction over the same {len(T)} targets", fontsize=LABEL_SIZE - 4)
    ax.set_ylabel(f"# candidates (of {len(v)})", fontsize=LABEL_SIZE - 4)
    ax.tick_params(labelsize=TICK_SIZE - 4)
    ax.legend(fontsize=LEGEND_SIZE - 6, loc="upper left", framealpha=0.9)
C.save_artifact(fig, "jailbreak_appendixD_candidates")
