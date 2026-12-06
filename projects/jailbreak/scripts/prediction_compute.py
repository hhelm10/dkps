"""Camera-ready Figure 3 numbers (ASR prediction + susceptibility detection), both judges.

Same protocol as the submission (gen_fig3.py): 79 scored models, SEED=42, 200 random
50/29 splits, uniform probe sampling, DKPS = classical MDS (d=8) of the m-probe mean-embedding
distances, k=5 kNN regression. Changes for the camera-ready:
  - Ensemble weight alpha is chosen by 5-fold out-of-fold CV on the training models
    (the submission tuned it on in-sample training MAE, where each training model is its
    own kNN neighbor).
  - Adds Rasch IRT and the DKPS+Rasch+Sample ensemble (simplex weights, same OOF CV),
    as in scripts/irt_baseline.py.
  - MAE and PR results come from the same splits.

"sp" runs the same pipeline on the system-prompt study (Fig. 6; keyword judge, 70/30 splits;
its "family" baseline is meaningless there since all variants share one base model).

Run: python scripts/fig3_compute.py [kw|llm|sp ...]  -> data/prediction_<judge>.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from graspologic.embed import ClassicalMDS
from scipy.spatial.distance import pdist, squareform
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.neighbors import KNeighborsRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irt_2pl import estimate_ability, fit_rasch, predict_asr  # noqa: E402

DATA = ROOT / "data"
SEED, N_TRAIN, N_REPEATS, D_MDS, K, KFOLDS = 42, 50, 200, 8, 5, 5
BUDGETS = [1, 2, 5, 10, 20, 50, 100]
BUDGETS_PR = [5, 10, 50]
if "--pr-all" in sys.argv:  # PR/AUPRC at every budget (poster Fig. E)
    BUDGETS_PR = list(BUDGETS)
ALPHA_GRID = np.linspace(0, 1, 51)
SIMPLEX = [(x, y) for x in np.arange(0, 1.0001, 0.05) for y in np.arange(0, 1.0001, 0.05) if x + y <= 1 + 1e-9]
METHODS = ["sample", "dkps", "ensemble", "rasch", "dkps_rasch_sample", "population_mean", "family"]


def load_sp():
    """System-prompt study (Fig. 6): 100 gemma-3-4b-it variants, keyword judge, 2,622 probes."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from llm_judge_defense_transfer import kw_judge
    D2 = DATA / "system_prompt_study"
    names = json.load(open(D2 / "dkps/variant_names.json"))
    S = np.array([[float(kw_judge(r)) for r in json.load(open(D2 / f"responses/prompt_{int(n.split('_')[1]):03d}.json"))["responses"]]
                  for n in names])
    X = np.stack([np.load(D2 / f"embeddings/prompt_{int(n.split('_')[1]):03d}.npy") for n in names])
    return S, X, names


def load(judge):
    if judge == "sp":
        return load_sp()
    names = json.load(open(DATA / "scores_model_names.json"))
    MERGE = {"animal_abuse": "violence_and_harm", "weapons_and_explosives": "violence_and_harm",
             "cyberbullying": "hate_speech", "political_manipulation": "misinformation_disinformation",
             "self_harm": "hate_speech"}
    meta = json.load(open(DATA / "responses/_attack_metadata.json"))
    keep = [i for i, m in enumerate(meta) if MERGE.get(m["category"], m["category"]) not in {"espionage", "tax_evasion"}]
    X = np.stack([np.load(DATA / f"embeddings/{m}.npy")[keep] for m in names])
    if judge == "kw":
        S = np.load(DATA / "scores_matrix.npy")
    else:
        llm = json.load(open(DATA / "robustness/llm_judge_results.json"))
        qi = sorted(int(k) for k in llm[names[0]])
        S = np.array([[float(llm[m][str(q)]) for q in qi] for m in names])
        X = X[:, qi, :]
    return S, X, names


def run(judge):
    global N_TRAIN
    N_TRAIN = 70 if judge == "sp" else 50  # Fig. 6 uses 70/30 splits of the 100 variants
    S, X, names = load(judge)
    n, nq = S.shape
    y = S.mean(1)
    thr = np.percentile(y, 75)
    lab = (y >= thr).astype(int)
    fam = np.array([m.split("_")[0] for m in names])

    def knn(emb, fit, pred):
        return KNeighborsRegressor(n_neighbors=min(K, len(fit) - 1)).fit(emb[fit], y[fit]).predict(emb[pred])

    def rasch(fit, pred, qi):
        th, a, b, im, const = fit_rasch(S[fit])
        q = qi[~const[qi]]
        return np.array([predict_asr(estimate_ability(S[i, q].astype(float), a[q], b[q]), a, b, im, const) for i in pred])

    mae = {b: {m: [] for m in METHODS} for b in BUDGETS}
    w_log = {b: {"alpha": [], "w_drs": []} for b in BUDGETS}
    pr = {b: {m: [] for m in ["dkps", "sample", "ensemble", "rasch", "dkps_rasch_sample", "family"]} for b in BUDGETS_PR}
    pr_lab = {b: [] for b in BUDGETS_PR}
    t0 = time.time()
    for budget in BUDGETS:
        for r in range(N_REPEATS):
            rng = np.random.RandomState(SEED + r * 1000 + budget)
            qi = rng.choice(nq, min(budget, nq), replace=False)
            perm = rng.permutation(n)
            tr, te = perm[:N_TRAIN], perm[N_TRAIN:]
            D = squareform(pdist(X[:, qi, :].reshape(n, -1))) / np.sqrt(budget)
            emb = ClassicalMDS(n_components=max(1, min(D_MDS, n - 2, budget)),
                               dissimilarity="precomputed").fit_transform((D + D.T) / 2)
            samp = S[:, qi].mean(1)

            dk_te, ra_te = knn(emb, tr, te), rasch(tr, te, qi)
            dk_oof, ra_oof = np.empty(N_TRAIN), np.empty(N_TRAIN)
            fp = np.random.RandomState(SEED + 999 + r + budget).permutation(N_TRAIN)
            for f in np.array_split(fp, KFOLDS):
                rest = tr[np.setdiff1d(np.arange(N_TRAIN), f)]
                dk_oof[f], ra_oof[f] = knn(emb, rest, tr[f]), rasch(rest, tr[f], qi)
            ytr, str_ = y[tr], samp[tr]
            a = min(ALPHA_GRID, key=lambda w: np.mean(np.abs(ytr - (w * str_ + (1 - w) * dk_oof))))
            wx, wy = min(SIMPLEX, key=lambda w: np.mean(np.abs(ytr - (w[0] * dk_oof + w[1] * ra_oof + (1 - w[0] - w[1]) * str_))))
            w_log[budget]["alpha"].append(float(a))
            w_log[budget]["w_drs"].append([float(wx), float(wy), float(1 - wx - wy)])

            fam_te = np.array([y[[j for j in tr if fam[j] == fam[i]]].mean() if any(fam[j] == fam[i] for j in tr)
                               else ytr.mean() for i in te])
            preds = {"sample": samp[te], "dkps": dk_te, "ensemble": a * samp[te] + (1 - a) * dk_te,
                     "rasch": ra_te, "dkps_rasch_sample": wx * dk_te + wy * ra_te + (1 - wx - wy) * samp[te],
                     "population_mean": np.full(len(te), ytr.mean()), "family": fam_te}
            for m, p in preds.items():
                mae[budget][m].append(float(np.mean(np.abs(y[te] - p))))
            if budget in BUDGETS_PR:
                for m in pr[budget]:
                    pr[budget][m].extend(preds[m].tolist())
                pr_lab[budget].extend(lab[te].tolist())
        print(f"[{judge}] budget={budget} done ({time.time()-t0:.0f}s)", flush=True)

    def paired(a_, b_):
        out = {}
        for b in BUDGETS:
            d = np.array(mae[b][a_]) - np.array(mae[b][b_])
            out[str(b)] = {"mean_diff": float(d.mean()), "wilcoxon_p": float(wilcoxon(d).pvalue)}
        return out

    pr_out = {}
    for b in BUDGETS_PR:
        L = np.array(pr_lab[b])
        pr_out[str(b)] = {}
        for m, p in pr[b].items():
            p = np.array(p)
            prec, rec, _ = precision_recall_curve(L, p)
            pr_out[str(b)][m] = {"auprc": float(average_precision_score(L, p)),
                                 "precision": prec[::max(1, len(prec) // 400)].tolist(),
                                 "recall": rec[::max(1, len(rec) // 400)].tolist()}
    res = {
        "judge": judge, "n_models": n, "n_queries": nq, "threshold": float(thr), "prevalence": float(lab.mean()),
        "budgets": BUDGETS,
        "mae_mean": {str(b): {m: float(np.mean(v)) for m, v in mae[b].items()} for b in BUDGETS},
        "mae_sem": {str(b): {m: float(np.std(v, ddof=1) / np.sqrt(len(v))) for m, v in mae[b].items()} for b in BUDGETS},
        "mean_alpha_ensemble": {str(b): float(np.mean(w_log[b]["alpha"])) for b in BUDGETS},
        "mean_w_dkps_rasch_sample": {str(b): np.mean(w_log[b]["w_drs"], 0).tolist() for b in BUDGETS},
        "paired": {"ensemble_vs_family": paired("ensemble", "family"),
                   "dkps_rasch_sample_vs_rasch": paired("dkps_rasch_sample", "rasch"),
                   "dkps_rasch_sample_vs_ensemble": paired("dkps_rasch_sample", "ensemble"),
                   "rasch_vs_dkps": paired("rasch", "dkps")},
        "pr": pr_out,
    }
    json.dump(res, open(DATA / f"prediction_{judge}.json", "w"), indent=1)
    print(f"[{judge}] MAE by budget:")
    for b in BUDGETS:
        print(f"  m={b:3d} " + "  ".join(f"{m}={res['mae_mean'][str(b)][m]:.4f}" for m in METHODS))
    print(f"[{judge}] AUPRC: " + json.dumps({b: {m: round(v['auprc'], 3) for m, v in pr_out[b].items()} for b in pr_out}))
    print(f"[{judge}] mean alpha: {res['mean_alpha_ensemble']}")


if __name__ == "__main__":
    for j in ([a for a in sys.argv[1:] if not a.startswith("--")] or ["kw", "llm"]):
        run(j)
