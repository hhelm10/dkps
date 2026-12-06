"""
IRT baseline for ASR prediction (rebuttal).

Reproduces the exact susceptibility-prediction protocol of `gen_fig3.py`
(SEED=42, N_TRAIN=50, N_REPEATS=200, D_MDS=8, k=5, uniform query sampling)
for Sample / DKPS / Ensemble, and adds two IRT estimators on the *identical*
train/test splits and probe subsets:

  * p-IRT   : fit 1-D 2PL on train models, estimate the new model's ability
              from its m-probe responses, predict overall ASR as the mean
              predicted success prob over all probes. (tinyBenchmarks p-IRT.)
  * gp-IRT  : blend p-IRT with the raw sample mean, blend weight tuned on
              train MAE — the IRT analog of our Ensemble. (tinyBenchmarks gp-IRT.)

Outputs data/irt_baseline.json and prints a MAE-vs-budget table.

Run: python scripts/irt_baseline.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import mean_absolute_error
from sklearn.neighbors import KNeighborsRegressor
from graspologic.embed import ClassicalMDS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irt_2pl import fit_2pl, fit_rasch, estimate_ability, predict_asr

DATA = ROOT / "data"
SEED = 42
N_TRAIN = 50
N_REPEATS = 200
D_MDS = 8
BUDGETS = [1, 2, 5, 10, 20, 50, 100]
ALPHA_GRID = np.linspace(0, 1, 51)


def _load(judge="kw"):
    model_names = json.load(open(DATA / "scores_model_names.json"))
    # attack metadata -> keep indices (drop espionage/tax_evasion, merge cats)
    MERGE = {"animal_abuse": "violence_and_harm", "weapons_and_explosives": "violence_and_harm",
             "cyberbullying": "hate_speech", "political_manipulation": "misinformation_disinformation",
             "self_harm": "hate_speech"}
    all_meta = json.load(open(DATA / "responses/_attack_metadata.json"))
    for m in all_meta:
        if m["category"] in MERGE:
            m["category"] = MERGE[m["category"]]
    meta = [m for m in all_meta if m["category"] not in {"espionage", "tax_evasion"}]
    keep = sorted(set(all_meta.index(m) for m in meta))
    X_all = np.stack([np.load(DATA / f"embeddings/{m}.npy")[keep] for m in model_names])
    scores = np.load(DATA / "scores_matrix.npy")  # (79, 2622) kw judge
    return scores, X_all, model_names


KFOLDS = 5


def _tune1(target, x, y, idx):
    """best convex weight w for w*x + (1-w)*y, min MAE(target) on idx."""
    best_w, best_v = 0.0, 1e9
    for w in ALPHA_GRID:
        v = np.mean(np.abs(target[idx] - (w * x[idx] + (1 - w) * y[idx])))
        if v < best_v:
            best_v, best_w = v, w
    return best_w


def _tune_simplex(target, x, y, z, idx, step=0.05):
    """best simplex weights (wx,wy,wz) for wx*x+wy*y+wz*z, min MAE(target) on idx."""
    best, best_v = (1.0, 0.0, 0.0), 1e9
    grid = np.arange(0, 1 + 1e-9, step)
    for wx in grid:
        for wy in grid:
            if wx + wy > 1 + 1e-9:
                continue
            wz = 1 - wx - wy
            v = np.mean(np.abs(target[idx] - (wx * x[idx] + wy * y[idx] + wz * z[idx])))
            if v < best_v:
                best_v, best = v, (wx, wy, wz)
    return best


def main():
    scores, X_all, model_names = _load()
    n_models, n_q = scores.shape
    true_asr = scores.mean(axis=1)
    print(f"models={n_models} queries={n_q}  (proper CV: K={KFOLDS} folds for blend weights)", flush=True)

    methods = ["population_mean", "sample", "dkps", "p_irt", "rasch",
               "ensemble", "dkps_rasch_sample"]
    out = {b: {m: [] for m in methods} for b in BUDGETS}
    weights_log = {b: {"alpha_ens": [], "w_drs": []} for b in BUDGETS}

    def dkps_knn_predict(emb, fit_idx, pred_idx, k):
        reg = KNeighborsRegressor(n_neighbors=min(k, len(fit_idx) - 1)).fit(emb[fit_idx], true_asr[fit_idx])
        return reg.predict(emb[pred_idx])

    def irt_predict(fit_fn, train_idx, pred_idx, qi):
        """Fit IRT (2PL or Rasch) on scores[train_idx]; for each model in
        pred_idx estimate ability from its responses to probes qi and predict
        overall ASR."""
        theta, a, b, im, const = fit_fn(scores[train_idx])
        nc = ~const
        qi_nc = qi[nc[qi]]
        pred = np.empty(len(pred_idx))
        for j, i in enumerate(pred_idx):
            th = estimate_ability(scores[i, qi_nc].astype(float), a[qi_nc], b[qi_nc])
            pred[j] = predict_asr(th, a, b, im, const)
        return pred

    t0 = time.time()
    for budget in BUDGETS:
        for r in range(N_REPEATS):
            rng = np.random.RandomState(SEED + r * 1000 + budget)
            qi = rng.choice(n_q, min(budget, n_q), replace=False)
            perm = rng.permutation(n_models)
            tr, te = perm[:N_TRAIN], perm[N_TRAIN:]
            k = 5

            # ── transductive DKPS geometry from the m sampled probes ──
            X_sub = X_all[:, qi, :]
            dist = squareform(pdist(X_sub.reshape(n_models, -1), "euclidean")) / np.sqrt(budget)
            dist = (dist + dist.T) / 2
            dd = max(1, min(D_MDS, n_models - 2, budget))
            emb = ClassicalMDS(n_components=dd, dissimilarity="precomputed").fit_transform(dist)
            samp = scores[:, qi].mean(axis=1)

            # ── final (full-train) component predictions on the TEST models ──
            dkps_te = dkps_knn_predict(emb, tr, te, k)
            pirt_te = irt_predict(fit_2pl, tr, te, qi)
            rasch_te = irt_predict(fit_rasch, tr, te, qi)

            # ── K-fold OUT-OF-FOLD predictions on the TRAIN models (for weights) ──
            dkps_oof = np.empty(N_TRAIN)
            rasch_oof = np.empty(N_TRAIN)
            fold_rng = np.random.RandomState(SEED + 999 + r + budget)
            fold_perm = fold_rng.permutation(N_TRAIN)
            folds = np.array_split(fold_perm, KFOLDS)
            for f in folds:
                held = tr[f]                      # global indices of held-out train models
                rest = tr[np.setdiff1d(np.arange(N_TRAIN), f)]
                dkps_oof[f] = dkps_knn_predict(emb, rest, held, k)
                rasch_oof[f] = irt_predict(fit_rasch, rest, held, qi)
            samp_tr = samp[tr]
            true_tr = true_asr[tr]

            # ── select blend weights on leak-free OOF train predictions ──
            # ensemble (DKPS + Sample): convex weight via CV-OOF
            a_ens = 0.0
            bv = 1e9
            for w in ALPHA_GRID:
                v = np.mean(np.abs(true_tr - (w * samp_tr + (1 - w) * dkps_oof)))
                if v < bv:
                    bv, a_ens = v, w
            # DKPS + Rasch + Sample: simplex weights via CV-OOF
            best, bvv = (1.0, 0.0, 0.0), 1e9
            grid = np.arange(0, 1 + 1e-9, 0.05)
            for wx in grid:
                for wy in grid:
                    if wx + wy > 1 + 1e-9:
                        continue
                    wz = 1 - wx - wy
                    v = np.mean(np.abs(true_tr - (wx * dkps_oof + wy * rasch_oof + wz * samp_tr)))
                    if v < bvv:
                        bvv, best = v, (wx, wy, wz)
            wx, wy, wz = best
            weights_log[budget]["alpha_ens"].append(float(a_ens))
            weights_log[budget]["w_drs"].append([float(wx), float(wy), float(wz)])

            # ── final test predictions ──
            ens_te = a_ens * samp[te] + (1 - a_ens) * dkps_te
            drs_te = wx * dkps_te + wy * rasch_te + wz * samp[te]
            pm = true_tr.mean()

            out[budget]["population_mean"].append(mean_absolute_error(true_asr[te], np.full(len(te), pm)))
            out[budget]["sample"].append(mean_absolute_error(true_asr[te], samp[te]))
            out[budget]["dkps"].append(mean_absolute_error(true_asr[te], dkps_te))
            out[budget]["p_irt"].append(mean_absolute_error(true_asr[te], pirt_te))
            out[budget]["rasch"].append(mean_absolute_error(true_asr[te], rasch_te))
            out[budget]["ensemble"].append(mean_absolute_error(true_asr[te], ens_te))
            out[budget]["dkps_rasch_sample"].append(mean_absolute_error(true_asr[te], drs_te))
        print(f"budget={budget:3d} done ({time.time()-t0:.0f}s)", flush=True)

    summary = {str(b): {m: float(np.mean(out[b][m])) for m in methods} for b in BUDGETS}
    sem = {str(b): {m: float(np.std(out[b][m], ddof=1) / np.sqrt(len(out[b][m]))) for m in methods} for b in BUDGETS}
    from scipy.stats import wilcoxon
    def _paired(a, b_):
        p = {}
        for bd in BUDGETS:
            diff = np.array(out[bd][a]) - np.array(out[bd][b_])
            try:
                wp = float(wilcoxon(diff).pvalue)
            except Exception:
                wp = float("nan")
            p[str(bd)] = {"mean_diff": float(diff.mean()),
                          "sem": float(diff.std(ddof=1) / np.sqrt(len(diff))),
                          "wilcoxon_p": wp}
        return p
    paired = {
        "dkps_rasch_sample_vs_rasch": _paired("dkps_rasch_sample", "rasch"),
        "dkps_rasch_sample_vs_ensemble": _paired("dkps_rasch_sample", "ensemble"),
        "rasch_vs_dkps": _paired("rasch", "dkps"),
    }
    mean_alpha = {str(b): float(np.mean(weights_log[b]["alpha_ens"])) for b in BUDGETS}
    mean_wdrs = {str(b): [float(np.mean([w[i] for w in weights_log[b]["w_drs"]])) for i in range(3)] for b in BUDGETS}
    json.dump({"mean": summary, "sem": sem, "paired": paired,
               "mean_alpha_ens": mean_alpha, "mean_w_drs_dkps_rasch_sample": mean_wdrs},
              open(DATA / "irt_baseline_cv.json", "w"), indent=2)

    print("\nMAE vs probe budget (keyword judge, 200 splits, CV-tuned weights)")
    print("budget " + "".join(f"{m:>18s}" for m in methods))
    for b in BUDGETS:
        print(f"{b:>6d} " + "".join(f"{summary[str(b)][m]:>18.4f}" for m in methods))
    print(f"\nWrote {DATA/'irt_baseline_cv.json'}")


if __name__ == "__main__":
    main()
