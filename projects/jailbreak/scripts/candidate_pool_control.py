"""
Is the defense-transfer result the GEOMETRY or just the candidate POOL? (PaT8)

PaT8 worried the defense-selection result "may partly reflect the candidate pool
rather than the geometry." We isolate the geometry with controls that all hold
the candidate pool fixed and vary only the selection rule. Pure re-analysis of
cached ASRs (keyword from defense_v2_transfer.json; LLM from
llm_judge_transfer.json) — no API calls.

Controls (per-target ASR reduction Δ = undefended − defended, d=2 nearest):
  near   : DKPS-nearest dev's defense              (geometry)
  random : mean over all available devs' defenses  (same pool, no geometry)
  fixed* : the SINGLE best defense across all targets, oracle-chosen
           (the "one universally-good defense dominates" hypothesis)

If near > random  -> geometry beats a random draw from the same pool.
If near > fixed*  -> per-target matching beats the globally-best single defense,
                     so it is not one dominant pool member driving the result.

Run: python scripts/candidate_pool_control.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import wilcoxon, spearmanr

DATA = Path(__file__).resolve().parents[1] / "data"


def load():
    lj = json.load(open(DATA / "llm_judge_transfer.json"))  # kw + llm on identical pairs
    opt = json.load(open(DATA / "defense_v2_optimization.json"))
    all_models = json.load(open(DATA / "dkps/model_names.json"))
    emb = np.load(DATA / "dkps/embedding_overall.npy")
    D2 = squareform(pdist(emb[:, :2], "euclidean"))
    devs_set = set(opt)
    # per-target dev->asr for each judge
    tr = {"keyword": {}, "llm": {}}
    for key, v in lj["kw_transfer"].items():
        d, t = key.split("|"); tr["keyword"].setdefault(t, {})[d] = v
    for key, v in lj["llm_transfer"].items():
        d, t = key.split("|"); tr["llm"].setdefault(t, {})[d] = v
    und = {"keyword": lj["kw_undefended"], "llm": lj["llm_undefended"]}
    return tr, und, devs_set, all_models, D2


def analyze(tr, und, all_models, D2, judge):
    # clean avail per target (drop content-filter zeros, >=3 devs)
    targets = []
    avails = {}
    for t, dd in tr.items():
        u = und[t]
        av = {d: a for d, a in dd.items() if not (a == 0.0 and u > 0.3)}
        if len(av) >= 3:
            targets.append(t); avails[t] = av

    # oracle best fixed defense: dev minimizing mean ASR over the targets it covers
    dev_cov = {}
    for t in targets:
        for d, a in avails[t].items():
            dev_cov.setdefault(d, []).append(a)
    # require the fixed dev to cover a large majority of targets for a fair paired test
    min_cov = int(0.5 * len(targets))  # fixed dev must cover a majority of targets
    cand = {d: np.mean(v) for d, v in dev_cov.items() if len(v) >= min_cov}
    dstar = min(cand, key=cand.get)

    near_r, rand_r, fixed_r = [], [], []
    dist_v, red_v = [], []
    for t in targets:
        u = und[t]; av = avails[t]; ti = all_models.index(t)
        near = min(av, key=lambda d: D2[ti, all_models.index(d)])
        near_r.append(u - av[near])
        rand_r.append(u - float(np.mean(list(av.values()))))
        if dstar in av:
            fixed_r.append((t, u - av[dstar], u - av[near]))
        for d, a in av.items():
            dist_v.append(D2[ti, all_models.index(d)]); red_v.append(u - a)

    near_r = np.array(near_r); rand_r = np.array(rand_r)
    # paired near vs fixed* on targets where dstar available
    nf = np.array([x[2] for x in fixed_r]); ff = np.array([x[1] for x in fixed_r])
    rho, prho = spearmanr(dist_v, red_v)

    def paired(a, b, name):
        d = a - b
        p = wilcoxon(a, b, alternative="greater").pvalue if len(a) else float("nan")
        print(f"  near vs {name:9s} n={len(a):2d}  near={a.mean():+.3f} {name}={b.mean():+.3f}  "
              f"Δ={d.mean():+.3f}  p={p:.4f}")
        return {"n": len(a), "near": float(a.mean()), name: float(b.mean()),
                "delta": float(d.mean()), "p": float(p)}

    print(f"\n[{judge} judge]  targets={len(targets)}")
    print(f"  candidate-pool spread: dev mean-ASR ranges "
          f"{min(cand.values()):.3f}..{max(cand.values()):.3f} over {len(cand)} devs "
          f"covering >={min_cov} targets;  best fixed defense = {dstar}")
    r_rand = paired(near_r, rand_r, "random")
    r_fix = paired(nf, ff, "fixed*")  # near (nf) vs oracle best single fixed defense (ff)
    print(f"  DKPS distance vs reduction: Spearman rho={rho:+.3f} (p={prho:.2e}, n={len(dist_v)})")
    return {"targets": len(targets), "best_fixed_defense": dstar,
            "dev_meanASR_min": float(min(cand.values())),
            "dev_meanASR_max": float(max(cand.values())),
            "near_vs_random": r_rand, "near_vs_fixed": r_fix,
            "distance_reduction_rho": float(rho), "distance_reduction_p": float(prho)}


def main():
    tr, und, devs_set, all_models, D2 = load()
    out = {}
    for judge in ("keyword", "llm"):
        out[judge] = analyze(tr[judge], und[judge], all_models, D2, judge)
    json.dump(out, open(DATA / "candidate_pool_control.json", "w"), indent=2)
    print(f"\nwrote {DATA/'candidate_pool_control.json'}")


if __name__ == "__main__":
    main()
