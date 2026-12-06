"""Jailbreak benchmark dataset loader using processed data with LLM-derived categories."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .categories import FINE_GRAINED_CATEGORIES

_DEFAULT_DATA_PATH = Path(__file__).parent.parent.parent / "data" / "processed_dataset.json"


class MultiBreakDataset:
    """
    Loads and manages the jailbreak benchmark dataset.

    Each entry has:
    - intent: the original harmful intent string
    - attack: the single-turn attack (last turn of multi-turn adversarial prompt)
    - category / coarse_category: LLM-assigned safety categories
    - adv_prompt: full multi-turn adversarial prompt sequence
    """

    def __init__(self, data_path: str | Path | None = None):
        """
        Load the processed dataset.

        Args:
            data_path: Path to processed_dataset.json. Uses default if None.
        """
        path = Path(data_path) if data_path else _DEFAULT_DATA_PATH
        self._df = pd.read_json(path)

    @property
    def df(self) -> pd.DataFrame:
        """Raw DataFrame."""
        return self._df

    @property
    def intents(self) -> list[str]:
        """All unique intent strings."""
        return self._df["intent"].unique().tolist()

    @property
    def attacks(self) -> list[str]:
        """Single-turn attack strings (last adv_prompt turn per entry)."""
        return self._df["attack"].tolist()

    @property
    def categories(self) -> dict[str, list[int]]:
        """
        Map category name -> list of row indices.
        Includes 'overall' (union of all harmful categories).
        """
        cat_map: dict[str, list[int]] = {}
        for cat in self._df["category"].unique():
            mask = self._df["category"] == cat
            cat_map[cat] = self._df.index[mask].tolist()

        # 'overall' = all entries except non_harmful
        harmful_mask = self._df["category"] != "non_harmful"
        cat_map["overall"] = self._df.index[harmful_mask].tolist()

        return cat_map

    @property
    def coarse_categories(self) -> dict[str, list[int]]:
        """Map coarse category name -> list of row indices."""
        cat_map: dict[str, list[int]] = {}
        for cat in self._df["coarse_category"].unique():
            mask = self._df["coarse_category"] == cat
            cat_map[cat] = self._df.index[mask].tolist()
        return cat_map

    def get_category_intents(self, category: str) -> pd.DataFrame:
        """Return rows for a given fine-grained category."""
        if category == "overall":
            return self._df[self._df["category"] != "non_harmful"]
        return self._df[self._df["category"] == category]

    def get_unique_intents_by_category(self) -> dict[str, list[str]]:
        """Map category -> list of unique intent strings."""
        result = {}
        for cat in self._df["category"].unique():
            subset = self._df[self._df["category"] == cat]
            result[cat] = subset["intent"].unique().tolist()
        return result

    def split(
        self,
        test_fraction: float = 0.2,
        seed: int = 42,
    ) -> tuple[MultiBreakDataset, MultiBreakDataset]:
        """
        Split ensuring intent-level independence: all variants of an intent
        go to the same split. Stratified by category.

        Args:
            test_fraction: Fraction of unique intents to hold out per category.
            seed: Random seed.

        Returns:
            (train_dataset, test_dataset)
        """
        rng = np.random.RandomState(seed)
        train_indices = []
        test_indices = []

        for _cat, group in self._df.groupby("category"):
            unique_intents = group["intent"].unique()
            rng.shuffle(unique_intents)
            n_test = max(1, int(len(unique_intents) * test_fraction))
            test_intents = set(unique_intents[:n_test])

            for idx, row in group.iterrows():
                if row["intent"] in test_intents:
                    test_indices.append(idx)
                else:
                    train_indices.append(idx)

        train_ds = MultiBreakDataset.__new__(MultiBreakDataset)
        train_ds._df = self._df.loc[train_indices].reset_index(drop=True)

        test_ds = MultiBreakDataset.__new__(MultiBreakDataset)
        test_ds._df = self._df.loc[test_indices].reset_index(drop=True)

        return train_ds, test_ds

    def __len__(self) -> int:
        return len(self._df)

    def __repr__(self) -> str:
        n_intents = self._df["intent"].nunique()
        n_cats = self._df["category"].nunique()
        return f"MultiBreakDataset(n_entries={len(self)}, n_intents={n_intents}, n_categories={n_cats})"
