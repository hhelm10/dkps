"""Camera-ready Figure 4 numbers, both judges, from one pipeline.

Inputs (all offline):
  data/llm_judge_transfer.json  kw + LLM ASRs for every cached (dev, target) pair on the
                                550-attack transfer sample, plus correctly-paired undefended ASRs
  data/transfer_dim_cv.json     nested leave-one-target-out choice of the nearest-dev space
  data/llm_judge_random_baseline.json   random in-context example baseline, 5 examples on the
                                550 sample, kw + LLM (scripts/llm_judge_random_baseline.py)
  data/dkps/*                   DKPS distances / names

Conventions (one rule for both judges):
  - targets: the 51 non-development targets; a dev is usable for target t unless its keyword
    defended ASR is exactly 0 while t's undefended keyword ASR > 0.3 (content-filter artifact);
    targets need >= 3 usable devs
  - near: nearest usable dev in the space chosen by nested CV (held-out per target)
  - family: mean over usable same-provider devs; random-dev: mean over all usable devs
  - scatter (distance dependence) uses the full DKPS distance matrix (no projection)
  - coverage curve uses each judge's modal CV space (it is a nearest-dev selection)
  - no xfer(size) baseline: its original code was never committed and proprietary sizes are undocumented

Run: python scripts/fig4_compute.py   -> data/transfer.json
"""
import json
from collections import Counter

import numpy as np
from graspologic.embed import ClassicalMDS
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr, wilcoxon, binomtest

from jailbreak_dkps.analysis.model_selection import kmedoids_select

D = "data/"
EXPENSIVE = {'openai_o1', 'openai_gpt-4-turbo', 'bytedance-seed_seed-1.6',
             'google_gemini-2.5-pro', 'openai_gpt-4o-2024-05-13', 'cohere_command-a',
             'mistralai_mixtral-8x22b-instruct', 'anthropic_claude-3.7-sonnet'}

res = json.load(open(D + "llm_judge_transfer.json"))
cv = json.load(open(D + "transfer_dim_cv.json"))
names = json.load(open(D + "dkps/model_names.json"))
Dfull = np.load(D + "dkps/distance_overall.npy")
rbase = json.load(open(D + "llm_judge_random_baseline.json"))


def space(s):
    if s == "full":
        return Dfull
    e = ClassicalMDS(n_components=int(s), dissimilarity="precomputed").fit_transform(Dfull)
    return squareform(pdist(e))


idx = {m: i for i, m in enumerate(names)}
tr = {j: {} for j in ("kw", "llm")}
for j in tr:
    for k, v in res[f"{j}_transfer"].items():
        d, t = k.split("|")
        tr[j].setdefault(t, {})[d] = v
und = {j: res[f"{j}_undefended"] for j in tr}
avail = {t: [d for d, x in a.items() if not (x == 0.0 and und["kw"][t] > 0.3)]
         for t, a in tr["kw"].items()}
targets = sorted(t for t, a in avail.items() if len(a) >= 3)
fam_of = lambda m: m.split("_")[0]

# dev pool exactly as in the original experiment (13 medoids from K=1..10 + 10 random)
cheap = [m for m in names if m not in EXPENSIVE]
ci = [idx[m] for m in cheap]
Dc = Dfull[np.ix_(ci, ci)]
medoid_sets = {k: kmedoids_select(Dc, cheap, k=k, seed=42) for k in range(1, 11)}
all_med = set().union(*medoid_sets.values())
remaining = [m for m in cheap if m not in all_med]
random_devs = list(np.random.RandomState(42).choice(remaining, 10, replace=False))

out = {"targets": targets, "medoid_sets": medoid_sets, "random_devs": random_devs}
for j in ("kw", "llm"):
    modal = Counter(cv[j]["chosen"]).most_common(1)[0][0]
    S_modal = space(modal)
    spaces = {s: space(s) for s in cv[j]["chosen"]}

    # nested-CV choice per held-out target (recomputed so we keep per-target values)
    all_spaces = list(cv[j]["in_sample_mean_by_space"])
    S_all = {s: space(s) for s in all_spaces}
    nearest = lambda t, S, pool: min(pool, key=lambda d: S[idx[t], idx[d]])
    table = {s: np.array([und[j][t] - tr[j][t][nearest(t, S, avail[t])] for t in targets])
             for s, S in S_all.items()}
    near, chosen = {}, {}
    for i, t in enumerate(targets):
        m = np.arange(len(targets)) != i
        best = max(all_spaces, key=lambda s: table[s][m].mean())
        chosen[t] = best
        near[t] = float(table[best][i])

    rdev = {t: und[j][t] - float(np.mean([tr[j][t][d] for d in avail[t]])) for t in targets}
    fam = {t: und[j][t] - float(np.mean([tr[j][t][d] for d in avail[t] if fam_of(d) == fam_of(t)]))
           for t in targets if any(fam_of(d) == fam_of(t) for d in avail[t])}
    oracle = {t: und[j][t] - min(tr[j][t][d] for d in avail[t]) for t in targets}
    rex = {t: und[j][t] - float(np.mean(rbase[t][j])) for t in targets}

    ft = sorted(fam)
    a_n, a_f = np.array([near[t] for t in ft]), np.array([fam[t] for t in ft])
    a_nr, a_r = np.array([near[t] for t in targets]), np.array([rdev[t] for t in targets])
    diff = a_n - a_f
    wins_n, wins_f = int((diff > 0).sum()), int((diff < 0).sum())
    stats = {
        "chosen_space_counts": dict(Counter(chosen.values())), "modal_space": modal,
        "n_targets": len(targets), "n_family": len(ft),
        "mean_undefended": float(np.mean([und[j][t] for t in targets])),
        "mean_reduction": {"near": float(a_nr.mean()), "random_dev": float(a_r.mean()),
                           "family_on_family_targets": float(a_f.mean()),
                           "near_on_family_targets": float(a_n.mean()),
                           "oracle": float(np.mean(list(oracle.values()))),
                           **({"random_example": float(np.mean(list(rex.values())))} if rex else {})},
        "near_minus_random": float((a_nr - a_r).mean()),
        "p_near_random": float(wilcoxon(a_nr, a_r, alternative="greater").pvalue),
        "near_minus_family": float(diff.mean()),
        "p_near_family": float(wilcoxon(a_n, a_f, alternative="greater").pvalue),
        "wins_near_vs_family": wins_n, "wins_family_vs_near": wins_f,
        "ties_near_family": len(ft) - wins_n - wins_f,
        "median_win_near": float(np.median(diff[diff > 0])) if wins_n else None,
        "mean_win_near": float(diff[diff > 0].mean()) if wins_n else None,
        "median_win_family": float(np.median(-diff[diff < 0])) if wins_f else None,
        "mean_win_family": float((-diff[diff < 0]).mean()) if wins_f else None,
        "wins_near_vs_random_dev": int((a_nr > a_r).sum()),
        "binom_p_near_vs_random_dev": float(binomtest(int((a_nr > a_r).sum()),
                                            int((a_nr != a_r).sum()), alternative="greater").pvalue),
    }
    if rex:
        a_x = np.array([rex[t] for t in targets])
        stats["random_dev_minus_random_example"] = float((a_r - a_x).mean())
        stats["p_random_dev_vs_random_example"] = float(wilcoxon(a_r, a_x).pvalue)
        stats["wins_near_vs_random_example"] = int((a_nr > a_x).sum())
        stats["binom_p_near_vs_random_example"] = float(binomtest(int((a_nr > a_x).sum()),
                                                  int((a_nr != a_x).sum()), alternative="greater").pvalue)

    # scatter: random devs x eval targets, distance = full DKPS distance
    dist, red = [], []
    for dv in random_devs:
        for t in targets:
            if dv in avail[t]:
                dist.append(float(Dfull[idx[dv], idx[t]]))
                red.append(und[j][t] - tr[j][t][dv])
    dist_a, red_a = np.array(dist), np.array(red)
    edges = np.percentile(dist_a, np.linspace(0, 100, 11))
    bx, by, bse = [], [], []
    for b in range(10):
        m = (dist_a >= edges[b]) & ((dist_a < edges[b + 1]) if b < 9 else (dist_a <= edges[b + 1]))
        bx.append(float(dist_a[m].mean())); by.append(float(red_a[m].mean()))
        bse.append(float(red_a[m].std() / np.sqrt(m.sum())))
    r_raw, p_raw = spearmanr(dist, red)
    r_bin, p_bin = spearmanr(bx, by)
    stats.update(scatter_n=len(dist), scatter_rho_raw=float(r_raw), scatter_p_raw=float(p_raw),
                 scatter_rho_binned=float(r_bin), scatter_p_binned=float(p_bin))

    # coverage curve in modal space, on a FIXED target set: targets for which every medoid and
    # every random dev has a transferred defense (each dev was applied to only ~30 targets, so
    # averaging over "whichever targets the selected devs cover" compares different targets)
    cov_targets = [t for t in targets
                   if all(m in avail[t] for k in medoid_sets for m in medoid_sets[k])
                   and all(r in avail[t] for r in random_devs)]

    def cov(sel):
        return float(np.mean([und[j][t] - tr[j][t][nearest(t, S_modal, sel)] for t in cov_targets]))
    rng = np.random.RandomState(42)
    cov_med, cov_rand, cov_worst = [], [], []
    for K in range(1, 11):
        cov_med.append(cov(medoid_sets[K]))
        trials = [cov(list(rng.choice(random_devs, K, replace=False))) for _ in range(500)]
        cov_rand.append(float(np.mean(trials))); cov_worst.append(float(np.min(trials)))
    stats["coverage_n_targets"] = len(cov_targets)
    stats["coverage_random_example"] = float(np.mean([rex[t] for t in cov_targets]))

    out[j] = {"stats": stats, "near": near, "chosen_space": chosen, "random_dev": rdev,
              "family": fam, "oracle": oracle, "random_example": rex,
              "undefended": {t: und[j][t] for t in targets},
              "scatter": {"distance": dist, "reduction": red, "bin_x": bx, "bin_y": by, "bin_se": bse},
              "coverage": {"k": list(range(1, 11)), "medoid": cov_med, "targets": cov_targets,
                           "random_mean": cov_rand, "random_worst": cov_worst}}
    print(f"\n[{j}] " + json.dumps(stats, indent=1))

json.dump(out, open(D + "transfer.json", "w"), indent=1)
print("\nwrote data/transfer.json")
