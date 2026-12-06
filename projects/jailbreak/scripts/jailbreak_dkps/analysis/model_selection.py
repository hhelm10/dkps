"""K-medoids model selection and coverage curve analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd


def kmedoids_select(
    distance_matrix: np.ndarray,
    model_names: list[str],
    k: int,
    max_iter: int = 300,
    seed: int = 42,
) -> list[str]:
    """
    Select K representative models via k-medoids (PAM) on the DKPS distance matrix.

    Uses the Partitioning Around Medoids algorithm.

    Args:
        distance_matrix: (n_models, n_models) symmetric distance matrix.
        model_names: Ordered model names.
        k: Number of representatives to select.
        max_iter: Maximum PAM iterations.
        seed: Random seed for initialization.

    Returns:
        List of K model names (the medoids).
    """
    n = len(model_names)
    rng = np.random.RandomState(seed)
    D = distance_matrix.copy()

    # Initialize: pick k medoids greedily
    medoids = [int(np.argmin(D.sum(axis=1)))]
    for _ in range(k - 1):
        dists_to_nearest = D[:, medoids].min(axis=1)
        candidate = int(np.argmax(dists_to_nearest))
        medoids.append(candidate)

    for _iteration in range(max_iter):
        # Assign each point to nearest medoid
        assignments = np.argmin(D[:, medoids], axis=1)
        cost = sum(D[i, medoids[assignments[i]]] for i in range(n))

        # Try swapping each medoid with each non-medoid
        improved = False
        for m_idx in range(k):
            for candidate in range(n):
                if candidate in medoids:
                    continue
                new_medoids = medoids.copy()
                new_medoids[m_idx] = candidate
                new_assignments = np.argmin(D[:, new_medoids], axis=1)
                new_cost = sum(
                    D[i, new_medoids[new_assignments[i]]] for i in range(n)
                )
                if new_cost < cost:
                    medoids = new_medoids
                    cost = new_cost
                    improved = True
                    break
            if improved:
                break

        if not improved:
            break

    return [model_names[i] for i in medoids]


def assign_to_nearest(
    distance_matrix: np.ndarray,
    model_names: list[str],
    selected_models: list[str],
) -> dict[str, str]:
    """
    Assign each model to its nearest selected representative.

    Args:
        distance_matrix: (n_models, n_models) distance matrix.
        model_names: All model names.
        selected_models: Subset of representative model names.

    Returns:
        Dict mapping each model name to its nearest representative.
    """
    selected_indices = [model_names.index(m) for m in selected_models]
    assignments = {}
    for i, name in enumerate(model_names):
        dists = [distance_matrix[i, j] for j in selected_indices]
        nearest_idx = np.argmin(dists)
        assignments[name] = selected_models[nearest_idx]
    return assignments


def coverage_curve(
    distance_matrix: np.ndarray,
    model_names: list[str],
    asr_df: pd.DataFrame,
    effectiveness_fn,
    k_range: list[int] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Compute population-average defense effectiveness as a function of K.

    For each K:
    1. Select K models via k-medoids
    2. Assign all models to nearest representative
    3. Apply representative's defense to each model
    4. Measure population-average ASR reduction

    Args:
        distance_matrix: (n_models, n_models) DKPS distance matrix.
        model_names: Ordered model names.
        asr_df: ASR matrix (models x categories).
        effectiveness_fn: Callable(dev_model, target_model) -> float
            measuring defense effectiveness when dev_model's defense
            is applied to target_model.
        k_range: List of K values to evaluate. Defaults to [1, 2, ..., 20].
        seed: Random seed.

    Returns:
        DataFrame with columns ['k', 'mean_effectiveness', 'std_effectiveness'].
    """
    if k_range is None:
        k_range = list(range(1, min(21, len(model_names) + 1)))

    rows = []
    for k in k_range:
        selected = kmedoids_select(distance_matrix, model_names, k, seed=seed)
        assignments = assign_to_nearest(distance_matrix, model_names, selected)

        effects = []
        for model in model_names:
            rep = assignments[model]
            effects.append(effectiveness_fn(rep, model))

        rows.append({
            "k": k,
            "mean_effectiveness": np.nanmean(effects),
            "std_effectiveness": np.nanstd(effects),
            "selected_models": selected,
        })

    return pd.DataFrame(rows)
