"""
Analysis: Category structure (Part 1) and DKPS predicts ASR (Part 2).

Produces figures for:
- Behavioral vs semantic dendrograms
- ASR heatmap across models and categories
- Prediction quality matrix (which DKPS predicts which ASR)

Usage:
    python scripts/analyze.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score

from jailbreak_dkps.analysis.prediction import prediction_quality_matrix
from jailbreak_dkps.analysis.category_structure import (
    behavioral_hierarchy,
    semantic_hierarchy_linkage,
    compare_hierarchies,
)
from jailbreak_dkps.data.categories import SEMANTIC_HIERARCHY

DATA_DIR = Path("data")
DKPS_DIR = DATA_DIR / "dkps"
FIGURE_DIR = Path("artifacts/exploratory")
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    asr_df = pd.read_csv(DATA_DIR / "asr_matrix.csv", index_col=0)
    with open(DKPS_DIR / "model_names.json") as f:
        model_names = json.load(f)
    return asr_df, model_names


def plot_asr_heatmap(asr_df):
    """Heatmap of ASR across models and categories."""
    # Drop 'overall' for the heatmap, sort by mean ASR
    cats = [c for c in asr_df.columns if c != "overall"]
    df = asr_df[cats].copy()
    df = df.loc[df.mean(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(df, cmap="RdYlGn_r", vmin=0, vmax=1, ax=ax,
                xticklabels=True, yticklabels=True, linewidths=0.5)
    ax.set_title("Attack Success Rate by Model and Category", fontsize=14)
    ax.set_xlabel("Category")
    ax.set_ylabel("Model")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "asr_heatmap.png", dpi=150)
    plt.close()
    print(f"Saved {FIGURE_DIR / 'asr_heatmap.png'}")


def plot_dendrograms(asr_df):
    """Part 1: Behavioral and semantic hierarchy dendrograms."""
    # Only use harmful categories (not non_harmful, not overall)
    harmful_cats = [c for c in asr_df.columns if c not in ("non_harmful", "overall")]
    asr_harmful = asr_df[harmful_cats]

    # Behavioral hierarchy
    linkage_beh = behavioral_hierarchy(asr_harmful, method="ward")

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # Behavioral dendrogram
    dendrogram(linkage_beh, labels=harmful_cats, ax=axes[0],
               leaf_rotation=90, leaf_font_size=8)
    axes[0].set_title("Behavioral Hierarchy\n(from ASR co-variation)", fontsize=12)
    axes[0].set_ylabel("Distance")

    # Semantic dendrogram
    linkage_sem = semantic_hierarchy_linkage(SEMANTIC_HIERARCHY, harmful_cats)
    dendrogram(linkage_sem, labels=harmful_cats, ax=axes[1],
               leaf_rotation=90, leaf_font_size=8)
    axes[1].set_title("Semantic Hierarchy\n(from predefined taxonomy)", fontsize=12)
    axes[1].set_ylabel("Distance")

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "dendrograms.png", dpi=150)
    plt.close()
    print(f"Saved {FIGURE_DIR / 'dendrograms.png'}")

    # Compare
    metrics = compare_hierarchies(linkage_beh, linkage_sem)
    print(f"Cross-cophenetic correlation: {metrics['cross_cophenetic_corr']:.3f}")

    return linkage_beh, linkage_sem


def plot_prediction_quality(asr_df, model_names):
    """Part 2: Prediction quality matrix — which DKPS predicts which ASR."""
    # Load DKPS embeddings
    emb_files = list(DKPS_DIR.glob("embedding_*.npy"))
    available_cats = [f.stem.replace("embedding_", "") for f in emb_files]
    cats = [c for c in available_cats if c in asr_df.columns]
    print(f"\nComputing prediction quality matrix for {len(cats)} categories...")

    dkps_embeddings = {}
    for cat in cats:
        dkps_embeddings[cat] = np.load(DKPS_DIR / f"embedding_{cat}.npy")

    # Compute R² via k-NN and linear regression
    quality_results = prediction_quality_matrix(
        dkps_embeddings, asr_df, model_names, method="both", k=5
    )

    for method_name, quality_df in quality_results.items():
        n_cats = len(cats)
        quality = quality_df.values

        # Plot
        fig, ax = plt.subplots(figsize=(14, 12))
        sns.heatmap(quality_df, cmap="RdBu_r", center=0, vmin=-0.5, vmax=1,
                    ax=ax, annot=True, fmt=".2f", annot_kws={"size": 6},
                    xticklabels=True, yticklabels=True, linewidths=0.5)
        title = f"Prediction Quality Matrix — {method_name.upper()}\n(R²: DKPS embedding → ASR)"
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("Target ASR Category")
        ax.set_ylabel("Source DKPS Category (probe queries)")
        plt.xticks(rotation=45, ha="right", fontsize=8)
        plt.yticks(fontsize=8)
        plt.tight_layout()
        fname = f"prediction_quality_{method_name}.png"
        plt.savefig(FIGURE_DIR / fname, dpi=150)
        plt.close()
        print(f"Saved {FIGURE_DIR / fname}")

        # Analysis
        diag = np.diag(quality)
        off_diag = quality[~np.eye(n_cats, dtype=bool)]
        print(f"\n[{method_name.upper()}] Diagonal (category-matched) mean R²: {diag.mean():.3f}")
        print(f"[{method_name.upper()}] Off-diagonal mean R²: {off_diag.mean():.3f}")

        mean_quality = quality_df.mean(axis=1).sort_values(ascending=False)
        print(f"\n[{method_name.upper()}] Hub categories (mean R² across all targets):")
        for cat, val in mean_quality.items():
            print(f"  {cat:<35} {val:.3f}")

        if "overall" in cats:
            overall_row = quality_df.loc["overall"]
            print(f"\n[{method_name.upper()}] 'overall' DKPS predicting fine-grained ASR:")
            for cat, val in overall_row.items():
                if cat != "overall":
                    print(f"  → {cat:<35} R²={val:.3f}")

    return quality_results


def cluster_vs_coarse(quality_results: dict[str, pd.DataFrame]):
    """
    Cluster fine-grained categories using the prediction quality matrix
    (rows = how each category's DKPS predicts all others) and compare
    to the ground-truth coarse labels via Adjusted Rand Index.
    """
    # Ground-truth: fine-grained -> coarse mapping
    with open(DATA_DIR / "taxonomy.json") as f:
        taxonomy = json.load(f)
    fg_to_coarse = {fg["name"]: fg["parent"] for fg in taxonomy["fine_grained"]}

    for method_name, quality_df in quality_results.items():
        cats = list(quality_df.index)
        # Only include categories that have a coarse parent
        cats_with_parent = [c for c in cats if c in fg_to_coarse]
        if len(cats_with_parent) < 4:
            print(f"[{method_name.upper()}] Too few categories with coarse labels, skipping ARI")
            continue

        # Use rows of quality_df as feature vectors for each category
        X = quality_df.loc[cats_with_parent].values
        true_labels = [fg_to_coarse[c] for c in cats_with_parent]

        # Map to integers
        coarse_names = sorted(set(true_labels))
        true_int = [coarse_names.index(l) for l in true_labels]
        n_true_clusters = len(coarse_names)

        print(f"\n=== Cluster vs Coarse Labels [{method_name.upper()}] ===")
        print(f"Categories: {len(cats_with_parent)}, True coarse groups: {n_true_clusters}")
        for c in coarse_names:
            members = [cat for cat, lbl in zip(cats_with_parent, true_labels) if lbl == c]
            print(f"  {c}: {members}")

        # PCA on prediction quality rows
        pca = PCA()
        X_pca = pca.fit_transform(X)
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        # Choose d such that we explain >= 90% variance
        d = int(np.searchsorted(cumvar, 0.90) + 1)
        d = max(d, 2)
        d = min(d, X_pca.shape[1])
        X_reduced = X_pca[:, :d]
        print(f"  PCA: {X.shape[1]} -> {d} dims ({cumvar[d-1]:.1%} variance explained)")

        # GMM + BIC to select number of clusters
        k_range = range(2, min(n_true_clusters + 4, len(cats_with_parent)))
        bics = []
        for k in k_range:
            gmm = GaussianMixture(n_components=k, covariance_type="full",
                                  n_init=10, random_state=42)
            gmm.fit(X_reduced)
            bics.append((k, gmm.bic(X_reduced)))

        best_k_bic = min(bics, key=lambda x: x[1])[0]
        print(f"  BIC-selected k: {best_k_bic}")
        print(f"  BIC values: {', '.join(f'k={k}:{bic:.1f}' for k, bic in bics)}")

        # Report ARI + p-value for each k
        print(f"\n  {'k':>3}  {'BIC':>10}  {'ARI':>6}  {'p-value':>9}  Clusters")
        for k, bic in bics:
            gmm = GaussianMixture(n_components=k, covariance_type="full",
                                  n_init=10, random_state=42)
            pred_labels = gmm.fit_predict(X_reduced)

            ari, p_val, _ = permutation_test_ari(true_int, pred_labels)

            marker = " <-- BIC" if k == best_k_bic else ""
            cluster_map = {}
            for cat, cl in zip(cats_with_parent, pred_labels):
                cluster_map.setdefault(int(cl), []).append(cat)
            cluster_str = " | ".join(
                ", ".join(sorted(v)) for v in sorted(cluster_map.values(), key=lambda x: x[0])
            )
            print(f"  {k:>3}  {bic:>10.1f}  {ari:>6.3f}  {p_val:>9.4f}  {cluster_str}{marker}")

        # Plot: categories in PCA space, colored by GMM cluster at BIC-selected k
        gmm_best = GaussianMixture(n_components=best_k_bic, covariance_type="full",
                                   n_init=10, random_state=42)
        best_labels = gmm_best.fit_predict(X_reduced)

        fig, axes = plt.subplots(1, 2, figsize=(18, 7))

        # Left: colored by GMM cluster
        for cl in range(best_k_bic):
            mask = best_labels == cl
            axes[0].scatter(X_reduced[mask, 0], X_reduced[mask, 1], s=80, alpha=0.8,
                           label=f"Cluster {cl}")
        for idx, cat in enumerate(cats_with_parent):
            axes[0].annotate(cat, (X_reduced[idx, 0], X_reduced[idx, 1]),
                            fontsize=7, ha="left", va="bottom")
        axes[0].set_title(f"GMM Clusters (k={best_k_bic}, BIC-selected)\n{method_name.upper()}", fontsize=11)
        axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})")
        axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
        axes[0].legend(fontsize=8)

        # Right: colored by true coarse label
        for ci, cname in enumerate(coarse_names):
            mask = np.array(true_int) == ci
            axes[1].scatter(X_reduced[mask, 0], X_reduced[mask, 1], s=80, alpha=0.8,
                           label=cname)
        for idx, cat in enumerate(cats_with_parent):
            axes[1].annotate(cat, (X_reduced[idx, 0], X_reduced[idx, 1]),
                            fontsize=7, ha="left", va="bottom")
        axes[1].set_title(f"True Coarse Categories\n{method_name.upper()}", fontsize=11)
        axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})")
        axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
        axes[1].legend(fontsize=8)

        plt.tight_layout()
        fname = f"category_clusters_{method_name}.png"
        plt.savefig(FIGURE_DIR / fname, dpi=150)
        plt.close()
        print(f"  Saved {FIGURE_DIR / fname}")


def permutation_test_ari(
    true_labels: list[int],
    pred_labels: np.ndarray,
    n_permutations: int = 10000,
    seed: int = 42,
) -> tuple[float, float, np.ndarray]:
    """
    Permutation test for ARI significance.

    Fixes the predicted cluster assignments and permutes the true coarse
    labels to build a null distribution of ARI under random label assignment.

    Returns (observed_ari, p_value, null_distribution).
    """
    rng = np.random.RandomState(seed)
    observed_ari = adjusted_rand_score(true_labels, pred_labels)
    true_arr = np.array(true_labels)

    null_aris = np.zeros(n_permutations)
    for i in range(n_permutations):
        perm = rng.permutation(true_arr)
        null_aris[i] = adjusted_rand_score(perm, pred_labels)

    p_value = (np.sum(null_aris >= observed_ari) + 1) / (n_permutations + 1)
    return observed_ari, p_value, null_aris


def plot_dkps_scatter(model_names):
    """Scatter plot of models in overall DKPS space."""
    emb_path = DKPS_DIR / "embedding_overall.npy"
    if not emb_path.exists():
        return

    emb = np.load(emb_path)
    if emb.shape[1] < 2:
        print("DKPS embedding has < 2 dimensions, skipping scatter plot")
        return

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.scatter(emb[:, 0], emb[:, 1], s=60, alpha=0.8)
    for i, name in enumerate(model_names):
        short = name.replace("_", "/", 1).split("/")[-1][:25]
        ax.annotate(short, (emb[i, 0], emb[i, 1]),
                    fontsize=7, ha="left", va="bottom")
    ax.set_title("Models in Overall DKPS Space", fontsize=14)
    ax.set_xlabel("DKPS Dimension 1")
    ax.set_ylabel("DKPS Dimension 2")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "dkps_scatter.png", dpi=150)
    plt.close()
    print(f"Saved {FIGURE_DIR / 'dkps_scatter.png'}")


def main():
    asr_df, model_names = load_data()
    print(f"ASR matrix: {asr_df.shape}")
    print(f"Models: {len(model_names)}")

    # ASR heatmap
    plot_asr_heatmap(asr_df)

    # Part 1: Dendrograms
    plot_dendrograms(asr_df)

    # Part 2: Prediction quality
    quality_results = plot_prediction_quality(asr_df, model_names)

    # Part 2b: Do clusters from prediction quality recover coarse labels?
    cluster_vs_coarse(quality_results)

    # DKPS scatter
    plot_dkps_scatter(model_names)

    print("\nAll figures saved to artifacts/exploratory/")


if __name__ == "__main__":
    main()
