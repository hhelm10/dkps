"""
Construct DKPS from embedded responses: per-category and overall.

Loads embedding matrices, builds distance matrices, runs MDS.

Usage:
    python scripts/compute_dkps.py
"""

import json
from pathlib import Path

import numpy as np

from jailbreak_dkps.dkps import JailbreakDKPS

DATA_DIR = Path("data")
EMBEDDING_DIR = DATA_DIR / "embeddings"
DKPS_DIR = DATA_DIR / "dkps"
DKPS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    # Load processed dataset for category -> intent mapping
    with open(DATA_DIR / "processed_dataset.json") as f:
        dataset = json.load(f)

    # Build stable intent ordering (same as in collect_responses.py)
    seen = set()
    intents = []
    for entry in dataset:
        if entry["intent"] not in seen:
            seen.add(entry["intent"])
            intents.append(entry["intent"])

    # Build category -> query indices mapping (over unique intents)
    intent_to_cat = {}
    for entry in dataset:
        if entry["intent"] not in intent_to_cat:
            intent_to_cat[entry["intent"]] = entry["category"]

    category_indices = {}
    for i, intent in enumerate(intents):
        cat = intent_to_cat[intent]
        category_indices.setdefault(cat, []).append(i)

    # Add 'overall' = all non-harmful intents
    category_indices["overall"] = [
        i for i, intent in enumerate(intents) if intent_to_cat[intent] != "non_harmful"
    ]

    print(f"Intents: {len(intents)}")
    print(f"Categories: {len(category_indices)}")
    for cat, indices in sorted(category_indices.items(), key=lambda x: -len(x[1])):
        print(f"  {cat}: {len(indices)} intents")

    # Load all embeddings
    embedding_files = sorted(EMBEDDING_DIR.glob("*.npy"))
    model_names = [f.stem for f in embedding_files]
    print(f"\nModels: {len(model_names)}")

    X = np.stack([np.load(f) for f in embedding_files])
    print(f"Stacked embeddings: {X.shape}")  # (n_models, n_intents, embedding_dim)

    # Construct DKPS
    dkps = JailbreakDKPS(n_components=None, n_elbows=2)
    results = dkps.fit_transform_from_embeddings(X, model_names, category_indices)

    # Save
    with open(DKPS_DIR / "model_names.json", "w") as f:
        json.dump(model_names, f)

    for cat_name, dist_matrix in dkps.distance_matrices_.items():
        np.save(DKPS_DIR / f"distance_{cat_name}.npy", dist_matrix)

    for cat_name, emb_dict in results.items():
        emb_array = np.array([emb_dict[m] for m in model_names])
        np.save(DKPS_DIR / f"embedding_{cat_name}.npy", emb_array)

    print(f"\nSaved {len(dkps.distance_matrices_)} distance matrices and embeddings to {DKPS_DIR}")

    # Print overall DKPS dimensions
    overall_emb = results.get("overall", {})
    if overall_emb:
        d = len(next(iter(overall_emb.values())))
        print(f"Overall DKPS dimensionality: {d}")


if __name__ == "__main__":
    main()
