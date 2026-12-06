"""Prediction quality matrix: how well DKPS from category i predicts ASR in category j."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor


def prediction_quality_matrix(
    dkps_embeddings: dict[str, np.ndarray],
    asr_df: pd.DataFrame,
    model_names: list[str],
    method: str = "both",
    k: int = 5,
) -> dict[str, pd.DataFrame]:
    """
    Compute the prediction quality matrix.

    Entry (i, j) measures how well DKPS embeddings from category-i probes
    predict category-j ASR across models, using R² from a single fit on
    all models.

    Args:
        dkps_embeddings: {category_name: np.array of shape (n_models, d)}.
        asr_df: DataFrame with rows=models, columns=categories, values=ASR.
        model_names: Ordered model names matching embedding rows.
        method: "knn", "linear", or "both".
        k: Number of neighbors for k-NN regression.

    Returns:
        Dict with keys "knn" and/or "linear", each a DataFrame of shape
        (n_source_categories, n_target_categories) with R² values.
    """
    source_cats = list(dkps_embeddings.keys())
    target_cats = list(asr_df.columns)
    k = min(k, len(model_names) - 1)

    results = {}
    methods = []
    if method in ("knn", "both"):
        methods.append(("knn", KNeighborsRegressor, {"n_neighbors": k}))
    if method in ("linear", "both"):
        methods.append(("linear", Ridge, {"alpha": 1.0}))

    for method_name, model_cls, model_kwargs in methods:
        quality = np.zeros((len(source_cats), len(target_cats)))
        for i, src_cat in enumerate(source_cats):
            X = dkps_embeddings[src_cat]
            for j, tgt_cat in enumerate(target_cats):
                y = asr_df.loc[model_names, tgt_cat].values
                model = model_cls(**model_kwargs)
                model.fit(X, y)
                quality[i, j] = model.score(X, y)

        results[method_name] = pd.DataFrame(
            quality, index=source_cats, columns=target_cats
        )

    return results


def identify_hub_categories(
    quality_matrix: pd.DataFrame, threshold: float = 0.1
) -> list[str]:
    """
    Identify "hub" probe categories whose queries are broadly predictive.

    A hub category has high average prediction quality across target categories.

    Args:
        quality_matrix: A prediction quality DataFrame (source x target).
        threshold: Minimum mean R² to qualify as a hub.

    Returns:
        List of category names that qualify as hubs, sorted by mean quality.
    """
    mean_quality = quality_matrix.mean(axis=1).sort_values(ascending=False)
    return mean_quality[mean_quality >= threshold].index.tolist()
