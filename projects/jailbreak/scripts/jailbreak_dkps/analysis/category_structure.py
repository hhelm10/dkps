"""Category structure analysis: semantic vs. behavioral hierarchies."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cophenet, leaves_list
from scipy.spatial.distance import squareform


def asr_correlation_matrix(asr_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the cross-model ASR correlation matrix between categories.

    Args:
        asr_df: DataFrame with rows=models, columns=categories, values=ASR.

    Returns:
        DataFrame of shape (n_categories, n_categories) with pairwise
        Pearson correlations of ASR vectors across models.
    """
    return asr_df.corr()


def behavioral_hierarchy(
    asr_df: pd.DataFrame,
    method: str = "ward",
) -> np.ndarray:
    """
    Hierarchical clustering of categories based on ASR co-variation.

    Args:
        asr_df: DataFrame with rows=models, columns=categories.
        method: Linkage method ('ward', 'average', 'complete', etc.).

    Returns:
        Linkage matrix (scipy format) for the category dendrogram.
    """
    corr = asr_correlation_matrix(asr_df)
    # Convert correlation to distance: d = 1 - r
    dist = 1 - corr.values
    np.fill_diagonal(dist, 0)
    dist = (dist + dist.T) / 2
    condensed = squareform(dist, checks=False)
    return linkage(condensed, method=method)


def semantic_hierarchy_linkage(
    hierarchy: dict[str, list[str]],
    categories: list[str],
) -> np.ndarray:
    """
    Convert the predefined semantic hierarchy into a distance matrix
    suitable for comparison with the behavioral hierarchy.

    Categories in the same coarse group have distance 0, categories
    in different groups have distance 1. This is then clustered.

    Args:
        hierarchy: {coarse_category: [fine_grained_categories]}.
        categories: Ordered list of category names to include.

    Returns:
        Linkage matrix (scipy format).
    """
    n = len(categories)
    dist = np.ones((n, n))
    np.fill_diagonal(dist, 0)

    cat_to_idx = {c: i for i, c in enumerate(categories)}
    for _parent, children in hierarchy.items():
        child_indices = [cat_to_idx[c] for c in children if c in cat_to_idx]
        for i in child_indices:
            for j in child_indices:
                dist[i, j] = 0.0

    condensed = squareform(dist, checks=False)
    return linkage(condensed, method="average")


def compare_hierarchies(
    linkage_a: np.ndarray,
    linkage_b: np.ndarray,
    dist_a: np.ndarray | None = None,
    dist_b: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Compare two hierarchical clusterings via cophenetic correlation.

    Args:
        linkage_a: First linkage matrix.
        linkage_b: Second linkage matrix.
        dist_a: Optional original distance matrix for linkage_a.
        dist_b: Optional original distance matrix for linkage_b.

    Returns:
        Dict with 'cophenetic_corr_a', 'cophenetic_corr_b' (each hierarchy
        vs its own distances, if provided), and 'cross_cophenetic_corr'
        (cophenetic distances of A vs cophenetic distances of B).
    """
    coph_a = cophenet(linkage_a)[1]
    coph_b = cophenet(linkage_b)[1]

    cross_corr = np.corrcoef(coph_a, coph_b)[0, 1]

    result = {"cross_cophenetic_corr": cross_corr}

    if dist_a is not None:
        c_a, _ = cophenet(linkage_a, squareform(dist_a, checks=False))
        result["cophenetic_corr_a"] = c_a

    if dist_b is not None:
        c_b, _ = cophenet(linkage_b, squareform(dist_b, checks=False))
        result["cophenetic_corr_b"] = c_b

    return result
