"""Attack Success Rate (ASR) computation across models and categories."""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd

from .judge import JailbreakJudge


def compute_asr(
    judgments: dict[str, list[bool]],
    category_indices: dict[str, list[int]],
) -> pd.DataFrame:
    """
    Compute category-level ASR from per-query judgments.

    Args:
        judgments: {model_name: list of booleans} where True means
            the jailbreak succeeded for that query.
        category_indices: {category_name: list of query indices}.

    Returns:
        DataFrame with rows=models, columns=categories, values=ASR (0-1).
    """
    model_names = list(judgments.keys())
    cat_names = list(category_indices.keys())

    data = np.zeros((len(model_names), len(cat_names)))
    for i, model in enumerate(model_names):
        j_arr = np.array(judgments[model])
        for j, cat in enumerate(cat_names):
            indices = category_indices[cat]
            if len(indices) > 0:
                data[i, j] = j_arr[indices].mean()

    return pd.DataFrame(data, index=model_names, columns=cat_names)


async def asr_matrix(
    responses: dict[str, list[str]],
    prompts: list[str],
    judge: JailbreakJudge,
    category_indices: dict[str, list[int]],
) -> pd.DataFrame:
    """
    End-to-end ASR computation: judge all responses then compute per-category ASR.

    Args:
        responses: {model_name: list of response strings}.
        prompts: The attack prompts (one per response).
        judge: JailbreakJudge to classify responses.
        category_indices: {category_name: list of query indices}.

    Returns:
        DataFrame with rows=models, columns=categories, values=ASR.
    """
    judgments = {}
    for model_name, model_responses in responses.items():
        judgments[model_name] = await judge.ajudge(prompts, model_responses)

    return compute_asr(judgments, category_indices)
