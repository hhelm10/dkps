"""Defense transferability analysis as a function of DKPS distance."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def defense_effectiveness(
    asr_before: pd.DataFrame,
    asr_after: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute defense effectiveness as relative ASR reduction.

    effectiveness = (ASR_before - ASR_after) / ASR_before

    Args:
        asr_before: ASR matrix without defense (models x categories).
        asr_after: ASR matrix with defense applied (models x categories).

    Returns:
        DataFrame of relative ASR reduction (same shape).
    """
    # Avoid division by zero
    safe_before = asr_before.replace(0, np.nan)
    return (asr_before - asr_after) / safe_before


def defense_transfer_curve(
    dev_model: str,
    effectiveness_df: pd.DataFrame,
    distance_matrix: np.ndarray,
    model_names: list[str],
) -> pd.DataFrame:
    """
    Compute defense effectiveness as a function of DKPS distance
    from the development model.

    Args:
        dev_model: Name of the model the defense was designed on.
        effectiveness_df: Defense effectiveness matrix (models x categories).
        distance_matrix: (n_models, n_models) DKPS distance matrix.
        model_names: Ordered model names matching distance matrix rows.

    Returns:
        DataFrame with columns ['model', 'dkps_distance', 'effectiveness']
        for each (model, category) pair. One row per target model.
    """
    dev_idx = model_names.index(dev_model)
    distances = distance_matrix[dev_idx]

    rows = []
    for i, model in enumerate(model_names):
        if model == dev_model:
            continue
        for cat in effectiveness_df.columns:
            eff = effectiveness_df.loc[model, cat]
            rows.append({
                "model": model,
                "category": cat,
                "dkps_distance": distances[i],
                "effectiveness": eff,
            })

    return pd.DataFrame(rows)


def transfer_distance_correlation(
    transfer_df: pd.DataFrame,
) -> dict[str, float]:
    """
    Measure correlation between DKPS distance and defense transfer.

    Args:
        transfer_df: Output of defense_transfer_curve.

    Returns:
        Dict with overall and per-category Spearman correlations.
    """
    overall_rho, overall_p = spearmanr(
        transfer_df["dkps_distance"], transfer_df["effectiveness"]
    )
    result = {"overall_rho": overall_rho, "overall_p": overall_p}

    for cat, group in transfer_df.groupby("category"):
        if len(group) > 2:
            rho, p = spearmanr(group["dkps_distance"], group["effectiveness"])
            result[f"{cat}_rho"] = rho
            result[f"{cat}_p"] = p

    return result
