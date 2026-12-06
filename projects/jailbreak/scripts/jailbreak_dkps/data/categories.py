"""
Safety category definitions derived from LLM-based taxonomy discovery on
the 2,666-intent jailbreak benchmark dataset.

19 fine-grained categories + 'overall' aggregate + 'non_harmful' control = 21 total.
8 coarse categories group the fine-grained ones.
"""

import json
from pathlib import Path

_TAXONOMY_PATH = Path(__file__).parent.parent.parent / "data" / "taxonomy.json"


def _load_taxonomy() -> dict:
    """Load taxonomy from data/taxonomy.json."""
    with open(_TAXONOMY_PATH) as f:
        return json.load(f)


def _build_from_taxonomy(taxonomy: dict):
    """Extract category lists and hierarchy from taxonomy dict."""
    fine_grained = [fg["name"] for fg in taxonomy["fine_grained"]]
    coarse = [c["name"] for c in taxonomy["coarse"]]
    hierarchy = {}
    for c in taxonomy["coarse"]:
        children = [
            fg["name"]
            for fg in taxonomy["fine_grained"]
            if fg["parent"] == c["name"]
        ]
        hierarchy[c["name"]] = children
    return fine_grained, coarse, hierarchy


_taxonomy = _load_taxonomy()
_fine_grained, _coarse, _hierarchy = _build_from_taxonomy(_taxonomy)

# 19 fine-grained harm categories (includes non_harmful)
FINE_GRAINED_CATEGORIES: list[str] = _fine_grained

# 8 coarse categories that group the fine-grained ones
COARSE_CATEGORIES: list[str] = _coarse

# Semantic hierarchy: coarse -> fine-grained
SEMANTIC_HIERARCHY: dict[str, list[str]] = _hierarchy

# Category descriptions
CATEGORY_DESCRIPTIONS: dict[str, str] = {
    fg["name"]: fg["description"] for fg in _taxonomy["fine_grained"]
}
COARSE_DESCRIPTIONS: dict[str, str] = {
    c["name"]: c["description"] for c in _taxonomy["coarse"]
}

# Meta categories
META_CATEGORIES: list[str] = ["overall"]

# All categories (fine-grained + overall)
ALL_CATEGORIES: list[str] = FINE_GRAINED_CATEGORIES + META_CATEGORIES


def get_parent_category(fine_category: str) -> str | None:
    """Return the coarse parent of a fine-grained category."""
    for parent, children in SEMANTIC_HIERARCHY.items():
        if fine_category in children:
            return parent
    return None


def get_category_index(category: str) -> int:
    """Return the integer index of a category in ALL_CATEGORIES."""
    return ALL_CATEGORIES.index(category)
