"""Camera-ready robustness table (Table 1): DKPS / Ensemble gain over Sample score across
DKPS dimension d (nomic) and embedding model (d=8), keyword judge, m in {5, 10, 50}.

Same protocol and seeds as Fig. 3 (79 models, 200 splits of 50/29, k=5 kNN, classical MDS).
Ensemble weight alpha is computed two ways on identical splits:
  - "insample": tuned on training MAE (the submission's method; reproduces the old table)
  - "cv":       5-fold out-of-fold CV on the training models (camera-ready)

Run: python scripts/robustness_table_cr.py  -> data/robustness.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from graspologic.embed import ClassicalMDS
from scipy.spatial.distance import pdist, squareform
from sklearn.neighbors import KNeighborsRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEED, N_TRAIN, N_REPEATS, K, KFOLDS = 42, 50, 200, 5, 5
BUDGETS = [5, 10, 50]
ALPHA_GRID = np.linspace(0, 1, 51)

names = json.load(open(DATA / "scores_model_names.json"))
S = np.load(DATA / "scores_matrix.npy")
y = S.mean(1)
n, nq = S.shape
meta = json.load(open(DATA / "responses/_attack_metadata.json"))
keep = np.array([i for i, m in enumerate(meta) if m["category"] not in {"espionage", "tax_evasion"}])
assert len(keep) == nq


def embeddings(emb):
    if emb == "nomic":
        return [np.load(DATA / f"embeddings/{m}.npy", mmap_mode="r") for m in names], keep
    return [np.load(DATA / f"embeddings_robustness/{emb}_{m}.npy", mmap_mode="r") for m in names], np.arange(nq)


def knn(E, fit, pred):
    return KNeighborsRegressor(n_neighbors=min(K, len(fit) - 1)).fit(E[fit], y[fit]).predict(E[pred])


def run(emb, d):
    mms, rows = embeddings(emb)
    out = {}
    for budget in BUDGETS:
        acc = {"sample": [], "dkps": [], "ens_insample": [], "ens_cv": []}
        for r in range(N_REPEATS):
            rng = np.random.RandomState(SEED + r * 1000 + budget)
            qi = rng.choice(nq, budget, replace=False)
            perm = rng.permutation(n)
            tr, te = perm[:N_TRAIN], perm[N_TRAIN:]
            X = np.stack([np.asarray(e[rows[qi]], dtype=np.float64) for e in mms])
            D = squareform(pdist(X.reshape(n, -1))) / np.sqrt(budget)
            E = ClassicalMDS(n_components=max(1, min(d, n - 2, budget)),
                             dissimilarity="precomputed").fit_transform((D + D.T) / 2)
            samp = S[:, qi].mean(1)
            pte = knn(E, tr, te)
            ptr_in = knn(E, tr, tr)  # in-sample (each training model is its own neighbor)
            oof = np.empty(N_TRAIN)
            fp = np.random.RandomState(SEED + 999 + r + budget).permutation(N_TRAIN)
            for f in np.array_split(fp, KFOLDS):
                oof[f] = knn(E, tr[np.setdiff1d(np.arange(N_TRAIN), f)], tr[f])
            ytr, st = y[tr], samp[tr]
            a_in = min(ALPHA_GRID, key=lambda w: np.mean(np.abs(ytr - (w * st + (1 - w) * ptr_in))))
            a_cv = min(ALPHA_GRID, key=lambda w: np.mean(np.abs(ytr - (w * st + (1 - w) * oof))))
            yt = y[te]
            acc["sample"].append(np.mean(np.abs(yt - samp[te])))
            acc["dkps"].append(np.mean(np.abs(yt - pte)))
            acc["ens_insample"].append(np.mean(np.abs(yt - (a_in * samp[te] + (1 - a_in) * pte))))
            acc["ens_cv"].append(np.mean(np.abs(yt - (a_cv * samp[te] + (1 - a_cv) * pte))))
        out[str(budget)] = {k: float(np.mean(v)) for k, v in acc.items()}
        print(f"  {emb} d={d} m={budget}: " + "  ".join(f"{k}={v:.4f}" for k, v in out[str(budget)].items()), flush=True)
    return out


configs = [("nomic", d) for d in (1, 2, 4, 8, 16)] + [(e, 8) for e in ("bge-large", "openai-small", "openai-large", "gemini")]
if len(sys.argv) > 1:
    configs = [c for c in configs if c[0] in sys.argv[1:]]
res = {f"{e}|d{d}": run(e, d) for e, d in configs}

old = json.load(open(DATA / "robustness_table.json"))
def old_cell(e, d, b):
    return old["nomic_by_d"][str(d)][b] if e == "nomic" else old["embedders_d8"][e][b]
dev = max(abs(res[f"{e}|d{d}"][b][k1] - old_cell(e, d, b)[k2])
          for e, d in configs for b in map(str, BUDGETS)
          for k1, k2 in (("dkps", "dkps_mae"), ("ens_insample", "ensemble_mae")))
print(f"\nmax |rebuild(in-sample alpha) - submitted table| = {dev:.5f}")
json.dump(res, open(DATA / "robustness.json", "w"), indent=1)

print("\nGain over Sample score (positive = better), camera-ready (CV alpha):")
print(f"{'config':>18} | " + " | ".join(f"DKPS m={b:<3} ENS m={b:<3}" for b in BUDGETS))
for e, d in configs:
    c = res[f"{e}|d{d}"]
    print(f"{e + ' d=' + str(d):>18} | " + " | ".join(
        f"{c[str(b)]['sample'] - c[str(b)]['dkps']:+.3f}      {c[str(b)]['sample'] - c[str(b)]['ens_cv']:+.3f}     " for b in BUDGETS))
