"""
Sweep MDS dimensionality for ASR prediction.

For each d in {1,2,3,4,6,8,12,16,20} and budget m in {5,10,50},
run 200 repeats of DKPS/Sample/Ensemble, report mean MAE.

Output:
    data/dim_sweep.json
    artifacts/exploratory/dim_sweep.png
"""

import json, sys, time
import numpy as np
from pathlib import Path
from scipy.spatial.distance import pdist, squareform
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error
from graspologic.embed import ClassicalMDS

sys.path.insert(0, ".")
from figure_style import *

DATA_DIR = Path("data")
SEED = 42
N_TRAIN = 50
N_REPEATS = 200
ALPHA_GRID = np.linspace(0, 1, 51)
DIMS = [1, 2, 3, 4, 6, 8, 12, 16, 20]
BUDGETS = [5, 10, 50]


def load_data():
    """Load scores, model names, and embeddings (keyword judge only)."""
    model_names = json.load(open(DATA_DIR / "scores_model_names.json"))

    # Load attack metadata and filter (matching gen_fig3.py exactly)
    MERGE = {
        "animal_abuse": "violence_and_harm",
        "weapons_and_explosives": "violence_and_harm",
        "cyberbullying": "hate_speech",
        "political_manipulation": "misinformation_disinformation",
        "self_harm": "hate_speech",
    }
    with open(DATA_DIR / "responses/_attack_metadata.json") as f:
        all_meta = json.load(f)
    for m in all_meta:
        if m["category"] in MERGE:
            m["category"] = MERGE[m["category"]]
    meta = [m for m in all_meta if m["category"] not in {"espionage", "tax_evasion"}]
    keep_orig = sorted(set(all_meta.index(m) for m in meta))

    # Embeddings
    X_all = np.stack([np.load(DATA_DIR / f"embeddings/{m}.npy")[keep_orig] for m in model_names])

    scores = np.load(DATA_DIR / "scores_matrix.npy")
    return scores, model_names, X_all


def compute():
    t0 = time.time()
    scores, model_names, X_all = load_data()
    n_models, n_queries = scores.shape
    true_asr = scores.mean(axis=1)
    print(f"Models: {n_models}, Queries: {n_queries}", flush=True)

    results = {}
    for d in DIMS:
        results[str(d)] = {}
        for budget in BUDGETS:
            dd = max(1, min(d, n_models - 2, budget))
            print(f"  d={d} (eff={dd}), m={budget}", flush=True)
            dkps_maes, sample_maes, ensemble_maes = [], [], []

            for r in range(N_REPEATS):
                rng = np.random.RandomState(SEED + r * 1000 + budget)
                qi = rng.choice(n_queries, min(budget, n_queries), replace=False)
                perm = rng.permutation(n_models)
                tr, te = perm[:N_TRAIN], perm[N_TRAIN:]

                X_sub = X_all[:, qi, :]
                dist = squareform(pdist(X_sub.reshape(n_models, -1), "euclidean")) / np.sqrt(budget)
                dist = (dist + dist.T) / 2
                emb = ClassicalMDS(n_components=dd, dissimilarity="precomputed").fit_transform(dist)

                samp = scores[:, qi].mean(axis=1)
                k = min(5, N_TRAIN - 1)
                knn = KNeighborsRegressor(n_neighbors=k).fit(emb[tr], true_asr[tr])
                ptr = knn.predict(emb[tr])
                pte = knn.predict(emb[te])

                # Fit alpha on training MAE
                ba, bv = 0, 1e9
                for a in ALPHA_GRID:
                    v = np.mean(np.abs(true_asr[tr] - (a * samp[tr] + (1 - a) * ptr)))
                    if v < bv:
                        bv, ba = v, a

                dkps_maes.append(mean_absolute_error(true_asr[te], pte))
                sample_maes.append(mean_absolute_error(true_asr[te], samp[te]))
                ensemble_maes.append(mean_absolute_error(true_asr[te], ba * samp[te] + (1 - ba) * pte))

            results[str(d)][str(budget)] = {
                "effective_d": dd,
                "dkps_mae": float(np.mean(dkps_maes)),
                "sample_mae": float(np.mean(sample_maes)),
                "ensemble_mae": float(np.mean(ensemble_maes)),
            }

    out = {"dims": DIMS, "budgets": BUDGETS, "results": results}
    with open(DATA_DIR / "dim_sweep.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved dim_sweep.json ({time.time() - t0:.0f}s)", flush=True)
    return out


def plot(data=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if data is None:
        with open(DATA_DIR / "dim_sweep.json") as f:
            data = json.load(f)

    dims = data["dims"]
    budgets = data["budgets"]
    results = data["results"]

    mcolors = {"DKPS": "#1f77b4", "Sample": "#d62728", "Ensemble": "#2ca02c"}
    bstyles = {5: ":", 10: "-", 50: "--"}

    fig, ax = plt.subplots(figsize=(8, 5))

    for budget in budgets:
        dkps_vals = [results[str(d)][str(budget)]["dkps_mae"] for d in dims]
        sample_vals = [results[str(d)][str(budget)]["sample_mae"] for d in dims]
        ensemble_vals = [results[str(d)][str(budget)]["ensemble_mae"] for d in dims]

        ls = bstyles[budget]
        ax.plot(dims, dkps_vals, linestyle=ls, color=mcolors["DKPS"],
                linewidth=LINE_WIDTH, marker="o", markersize=MARKER_SIZE)
        ax.plot(dims, sample_vals, linestyle=ls, color=mcolors["Sample"],
                linewidth=LINE_WIDTH, marker="s", markersize=MARKER_SIZE)
        ax.plot(dims, ensemble_vals, linestyle=ls, color=mcolors["Ensemble"],
                linewidth=LINE_WIDTH, marker="D", markersize=MARKER_SIZE)

    # Method legend
    from matplotlib.lines import Line2D
    method_handles = [
        Line2D([0], [0], color=mcolors["DKPS"], linewidth=LINE_WIDTH, marker="o",
               markersize=MARKER_SIZE, label="DKPS"),
        Line2D([0], [0], color=mcolors["Sample"], linewidth=LINE_WIDTH, marker="s",
               markersize=MARKER_SIZE, label="Sample"),
        Line2D([0], [0], color=mcolors["Ensemble"], linewidth=LINE_WIDTH, marker="D",
               markersize=MARKER_SIZE, label="Ensemble"),
    ]
    budget_handles = [
        Line2D([0], [0], color="black", linestyle=bstyles[b], linewidth=LINE_WIDTH,
               label=f"m = {b}") for b in budgets
    ]
    l1 = ax.legend(handles=method_handles, fontsize=LEGEND_SIZE - 2, loc="upper right",
                   framealpha=0.9, title="Method", title_fontsize=LEGEND_SIZE - 2)
    ax.legend(handles=budget_handles, fontsize=LEGEND_SIZE - 2, loc="center right",
              framealpha=0.9, title="Budget", title_fontsize=LEGEND_SIZE - 2)
    ax.add_artist(l1)

    ax.set_xlabel("MDS Dimensionality (d)", fontsize=LABEL_SIZE)
    ax.set_ylabel("MAE", fontsize=LABEL_SIZE)
    ax.set_title("ASR Prediction MAE vs MDS Dimensionality", fontsize=TITLE_SIZE, fontweight="bold")
    ax.set_xticks(dims)
    ax.tick_params(labelsize=TICK_SIZE)

    out_path = "artifacts/exploratory/dim_sweep.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        plot()
    else:
        data = compute()
        plot(data)
