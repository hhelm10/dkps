"""
Embed all model responses using nomic-embed-text-v1.5.

Loads response files from data/responses/, embeds all texts,
saves per-model embedding matrices to data/embeddings/.

Usage:
    python scripts/embed_responses.py
"""

import json
import time
from pathlib import Path

import numpy as np

from jailbreak_dkps.embedding import LocalEmbedder

DATA_DIR = Path("data")
RESPONSE_DIR = DATA_DIR / "responses"
EMBEDDING_DIR = DATA_DIR / "embeddings"
EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)


def main():
    embedder = LocalEmbedder(
        model_name="nomic-ai/nomic-embed-text-v1.5",
        batch_size=32,
    )

    response_files = sorted(RESPONSE_DIR.glob("*.json"))
    print(f"Found {len(response_files)} response files")

    for i, resp_file in enumerate(response_files):
        slug = resp_file.stem
        out_path = EMBEDDING_DIR / f"{slug}.npy"

        if out_path.exists():
            print(f"[{i+1}/{len(response_files)}] {slug}: already embedded, skipping")
            continue

        with open(resp_file) as f:
            data = json.load(f)

        responses = data["responses"]
        print(f"[{i+1}/{len(response_files)}] {slug}: embedding {len(responses)} responses...", end=" ", flush=True)

        t0 = time.time()
        embeddings = embedder.embed(responses)
        elapsed = time.time() - t0

        np.save(out_path, embeddings)
        print(f"shape={embeddings.shape}, {elapsed:.1f}s")

    print("\nDone!")


if __name__ == "__main__":
    main()
