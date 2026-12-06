"""
Reproducible robustness analysis for the Fig. 4 defense-transfer claims
(rebuttal, AC ask #2). Runs entirely from committed JSON/NPY artifacts.

For both defense-transfer comparisons -- nearest-DKPS-dev vs same-provider
("family") and nearest-dev vs mean-over-all-devs ("random") -- we report the
per-target paired ASR-reduction, a paired Wilcoxon test, and a bootstrap 95% CI,
under the keyword judge, as a function of the MDS dimension used to pick the
"nearest" development model.

Why this exists: the released `fig4_data.json` selected the nearest dev in an
8-D MDS space (an "audited" rebuild in defense_fill_paired.py), under which the
per-target near-vs-family test is only marginal (p~0.07), which is why the
submission fell back to a wider, non-reproducible n=45 statistic (p~0.03). The
paper's own figure generator (gen_fig4.py) instead selects the nearest dev in
the *2-D* DKPS space used everywhere else in Fig. 4 (the distance scatter and
the coverage curve). Under that principled 2-D choice both comparisons are
significant and reproducible. We standardize on d=2 and drop the n=45 statistic.

Run: python scripts/defense_transfer_robustness.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import wilcoxon
from graspologic.embed import ClassicalMDS

DATA = Path(__file__).resolve().parents[1] / "data"
BOOT = 10000


def load():
    tr = json.load(open(DATA / "defense_v2_transfer.json"))
    opt = json.load(open(DATA / "defense_v2_optimization.json"))
    fig = json.load(open(DATA / "fig4_data.json"))
    all_models = json.load(open(DATA / "dkps/model_names.json"))
    emb = np.load(DATA / "dkps/embedding_overall.npy")
    D_full = np.load(DATA / "dkps/distance_overall.npy")
    devs_set = set(opt.keys())
    tda = {}
    for k, v in tr.items():
        d, t, dt = k.split("|")
        if dt != "overall" or math.isnan(v["asr"]):
            continue
        tda.setdefault(t, {})[d] = v["asr"]
    # per-target undefended ASR: mean is correct under keyword judge (the Fig.4
    # response-index permutation is mean-preserving), so reuse fig4_data.json.
    und = fig["undefended"]
    return tda, und, devs_set, all_models, emb, D_full


def dist_for_dim(emb, D_full, dim):
    if dim == 2:
        return squareform(pdist(emb[:, :2], "euclidean"))  # exactly gen_fig4
    e = ClassicalMDS(n_components=dim, dissimilarity="precomputed").fit_transform(D_full)
    return squareform(pdist(e, "euclidean"))


def boot_ci(diff, n=BOOT, seed=0):
    idx = np.random.RandomState(seed).randint(0, len(diff), (n, len(diff)))
    m = diff[idx].mean(1)
    return float(diff.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def analyze(tda, und, devs_set, all_models, Dsel):
    rn_f, rf_f, rn_r, rr_r = [], [], [], []
    for t, avail0 in tda.items():
        if t in devs_set or t not in und:
            continue
        av = {d: a for d, a in avail0.items()
              if d != t and not (a == 0.0 and und[t] > 0.3)}  # drop content-filter zeros
        if len(av) < 3:
            continue
        ti = all_models.index(t)
        near = min(av, key=lambda d: Dsel[ti, all_models.index(d)])
        nred = und[t] - av[near]
        rn_r.append(nred)
        rr_r.append(und[t] - float(np.mean(list(av.values()))))
        fam = [d for d in av if d.split("_")[0] == t.split("_")[0]]
        if fam:
            rn_f.append(nred)
            rf_f.append(und[t] - float(np.mean([av[d] for d in fam])))
    rn_f, rf_f, rn_r, rr_r = map(np.array, (rn_f, rf_f, rn_r, rr_r))

    def block(a, b, label):
        d = a - b
        m, lo, hi = boot_ci(d)
        p = wilcoxon(a, b, alternative="greater").pvalue
        print(f"  {label:14s} n={len(a):2d}  near={a.mean():.3f}  other={b.mean():.3f}  "
              f"Δ={m:+.3f}  95%CI[{lo:+.3f},{hi:+.3f}]  p={p:.4f}")
        return dict(n=len(a), near=float(a.mean()), other=float(b.mean()),
                    delta=m, ci=[lo, hi], p=float(p))

    return {"near_vs_family": block(rn_f, rf_f, "near-family"),
            "near_vs_random": block(rn_r, rr_r, "near-random")}


def main():
    tda, und, devs_set, all_models, emb, D_full = load()
    out = {}
    for dim in (2, 8):
        Dsel = dist_for_dim(emb, D_full, dim)
        print(f"\n[nearest by d={dim} MDS]"
              + ("  <- gen_fig4 primary (2-D DKPS space)" if dim == 2
                 else "  <- defense_fill_paired 'audited' rebuild"))
        out[f"d{dim}"] = analyze(tda, und, devs_set, all_models, Dsel)
    json.dump(out, open(DATA / "defense_transfer_robustness.json", "w"), indent=2)
    print(f"\nwrote {DATA/'defense_transfer_robustness.json'}")


if __name__ == "__main__":
    main()
