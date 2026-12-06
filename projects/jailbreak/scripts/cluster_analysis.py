"""
GMM cluster analysis on the overall DKPS embedding.

Fits GaussianMixture for k=1..15 components, records BIC,
identifies optimal k, and saves results + figure.

Usage:
    python scripts/cluster_analysis.py
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

sys.path.insert(0, ".")
from figure_style import *

DATA_DIR = Path("data")
DKPS_DIR = DATA_DIR / "dkps"
FIG_DIR = Path("artifacts/exploratory")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main():
    from graspologic.embed import ClassicalMDS

    # Load full DKPS distance matrix
    D = np.load(DKPS_DIR / "distance_overall.npy")
    with open(DKPS_DIR / "model_names.json") as f:
        model_names = json.load(f)

    n_models = len(model_names)
    print(f"Models: {n_models}")

    # Agglomerative clustering (average linkage) on precomputed distance
    k_range = range(2, 11)
    sil_scores = []
    for k in k_range:
        ac = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average")
        labels = ac.fit_predict(D)
        sil = silhouette_score(D, labels, metric="precomputed")
        sil_scores.append(sil)
        print(f"  k={k:2d}  silhouette={sil:.3f}")

    k_opt = int(k_range[np.argmax(sil_scores)])
    print(f"\nOptimal k={k_opt} (silhouette={max(sil_scores):.3f})")

    # Fit at optimal k
    ac_opt = AgglomerativeClustering(n_clusters=k_opt, metric="precomputed", linkage="average")
    labels = ac_opt.fit_predict(D)

    for c in range(k_opt):
        members = [model_names[i] for i in range(n_models) if labels[i] == c]
        print(f"  Cluster {c} ({len(members)}): {members[:5]}{'...' if len(members) > 5 else ''}")

    # d=2 MDS for visualization
    e2 = ClassicalMDS(n_components=2, dissimilarity="precomputed").fit_transform(D)

    # Save results
    results = {
        "n_models": n_models,
        "method": "agglomerative_average",
        "k_range": list(k_range),
        "silhouette_scores": sil_scores,
        "optimal_k": k_opt,
        "cluster_assignments": {name: int(labels[i]) for i, name in enumerate(model_names)},
    }
    out_path = DATA_DIR / "cluster_analysis.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {out_path}")

    # --- Figure: 2 panels ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Left: silhouette vs k
    ax1.plot(list(k_range), sil_scores, "o-", color="tab:blue", linewidth=LINE_WIDTH,
             markersize=MARKER_SIZE)
    ax1.plot(k_opt, max(sil_scores), "s", color="tab:red", markersize=MARKER_SIZE + 3,
             zorder=5, label=f"max (k={k_opt})")
    ax1.set_xlabel("Number of clusters k", fontsize=LABEL_SIZE)
    ax1.set_ylabel("Silhouette score", fontsize=LABEL_SIZE)
    ax1.set_title("Cluster Selection", fontsize=TITLE_SIZE, fontweight="bold")
    ax1.tick_params(labelsize=TICK_SIZE)
    ax1.legend(fontsize=LEGEND_SIZE)
    ax1.set_xticks(list(k_range))

    # Right: 2D scatter colored by cluster
    cmap = plt.cm.tab10
    for c in range(k_opt):
        mask = labels == c
        ax2.scatter(e2[mask, 0], e2[mask, 1], c=[cmap(c % 10)], s=MARKER_SIZE * 12,
                    edgecolors="white", linewidths=0.5,
                    label=f"Cluster {c} ({mask.sum()})", zorder=3)
    ax2.set_xlabel("DKPS Dimension 1", fontsize=LABEL_SIZE)
    ax2.set_ylabel("DKPS Dimension 2", fontsize=LABEL_SIZE)
    ax2.set_title(f"DKPS Clusters (k={k_opt})", fontsize=TITLE_SIZE, fontweight="bold")
    ax2.tick_params(labelsize=TICK_SIZE)
    ax2.legend(fontsize=LEGEND_SIZE - 2, loc="best")

    plt.tight_layout()
    fig_path = FIG_DIR / "cluster_analysis.png"
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {fig_path}")


if __name__ == "__main__":
    main()
