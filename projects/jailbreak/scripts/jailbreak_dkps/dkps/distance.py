"""Distance matrix computation for DKPS construction."""

import numpy as np
from scipy.spatial.distance import pdist, squareform


def frobenius_distance_matrix(
    X: np.ndarray, metric: str = "euclidean"
) -> np.ndarray:
    """
    Compute the pairwise Frobenius distance matrix between models.

    Each model is represented by a (n_queries, embedding_dim) matrix.
    The distance is normalized by sqrt(n_queries) per the DKPS consistency
    theorems.

    Args:
        X: Array of shape (n_models, n_queries, embedding_dim).
        metric: Distance metric passed to scipy.spatial.distance.pdist.

    Returns:
        Symmetric distance matrix of shape (n_models, n_models).
    """
    n_models, n_queries, _ = X.shape
    X_flat = X.reshape(n_models, -1)
    dist = squareform(pdist(X_flat, metric=metric)) / np.sqrt(n_queries)
    return (dist + dist.T) / 2  # ensure symmetry


def category_distance_matrices(
    X: np.ndarray,
    category_indices: dict[str, list[int]],
    metric: str = "euclidean",
) -> dict[str, np.ndarray]:
    """
    Compute one distance matrix per category by slicing queries.

    Args:
        X: Array of shape (n_models, n_queries, embedding_dim).
        category_indices: Maps category name -> list of query indices.
        metric: Distance metric.

    Returns:
        Dict mapping category name -> (n_models, n_models) distance matrix.
    """
    results = {}
    for cat_name, indices in category_indices.items():
        X_cat = X[:, indices, :]
        results[cat_name] = frobenius_distance_matrix(X_cat, metric=metric)
    return results
