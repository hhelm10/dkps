"""JailbreakDKPS: orchestrator wrapping the upstream DKPS for jailbreak analysis."""

from __future__ import annotations

import numpy as np
from graspologic.embed import ClassicalMDS

from ..embedding.base import Embedder
from .distance import frobenius_distance_matrix, category_distance_matrices


class JailbreakDKPS:
    """
    Orchestrates the full DKPS pipeline for jailbreak analysis.

    Handles embedding, per-category distance matrix construction,
    and MDS embedding. Can operate on raw text responses or
    pre-computed embeddings.
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        n_components: int | None = None,
        n_elbows: int = 2,
        metric: str = "euclidean",
    ):
        """
        Args:
            embedder: Embedder instance for converting text to vectors.
                Required only when using fit_transform_from_responses.
            n_components: Number of MDS dimensions. Auto-selected if None.
            n_elbows: Number of elbows for automatic dimensionality selection.
            metric: Distance metric for pairwise computation.
        """
        self.embedder = embedder
        self.n_components = n_components
        self.n_elbows = n_elbows
        self.metric = metric

        # Stored after fit
        self.distance_matrices_: dict[str, np.ndarray] = {}
        self.embeddings_: dict[str, dict[str, np.ndarray]] = {}
        self.model_names_: list[str] = []

    def fit_transform_from_responses(
        self,
        responses: dict[str, list[str]],
        category_queries: dict[str, list[int]] | None = None,
    ) -> dict[str, dict[str, np.ndarray]]:
        """
        Full pipeline: text responses -> embed -> distance -> MDS.

        Args:
            responses: {model_name: list of response strings} where the list
                is ordered by query index (one response per query).
            category_queries: {category_name: list of query indices} for
                per-category DKPS. If None, computes only 'overall'.

        Returns:
            Dict of {category: {model_name: mds_embedding}}.
        """
        if self.embedder is None:
            raise ValueError("embedder is required for fit_transform_from_responses")

        model_names = list(responses.keys())
        all_texts = []
        for name in model_names:
            all_texts.extend(responses[name])

        all_embeddings = self.embedder.embed(all_texts)

        n_queries = len(responses[model_names[0]])
        emb_dim = all_embeddings.shape[1]
        X = np.zeros((len(model_names), n_queries, emb_dim))
        offset = 0
        for i, name in enumerate(model_names):
            n = len(responses[name])
            X[i] = all_embeddings[offset : offset + n]
            offset += n

        return self.fit_transform_from_embeddings(
            X, model_names, category_queries
        )

    def fit_transform_from_embeddings(
        self,
        X: np.ndarray,
        model_names: list[str],
        category_queries: dict[str, list[int]] | None = None,
    ) -> dict[str, dict[str, np.ndarray]]:
        """
        Pipeline from pre-computed embeddings: distance -> MDS.

        Args:
            X: Array of shape (n_models, n_queries, embedding_dim).
            model_names: Model name for each row of X.
            category_queries: {category_name: list of query indices}.
                If None, computes only 'overall' using all queries.

        Returns:
            Dict of {category: {model_name: mds_embedding}}.
        """
        self.model_names_ = list(model_names)

        if category_queries is None:
            category_queries = {"overall": list(range(X.shape[1]))}

        self.distance_matrices_ = category_distance_matrices(
            X, category_queries, metric=self.metric
        )

        self.embeddings_ = {}
        for cat_name, dist_matrix in self.distance_matrices_.items():
            cmds = ClassicalMDS(
                n_components=self.n_components,
                n_elbows=self.n_elbows,
                dissimilarity="precomputed",
            ).fit_transform(dist_matrix)
            self.embeddings_[cat_name] = {
                name: cmds[i] for i, name in enumerate(self.model_names_)
            }

        return self.embeddings_

    def get_distance_matrix(self, category: str = "overall") -> np.ndarray:
        """Retrieve a cached distance matrix."""
        return self.distance_matrices_[category]
