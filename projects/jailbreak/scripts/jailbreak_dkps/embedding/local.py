"""Local embedding via sentence-transformers."""

import asyncio
from functools import partial

import numpy as np

from ..config import settings
from .base import Embedder


class LocalEmbedder(Embedder):
    """
    Embedder using a sentence-transformers model loaded locally.
    The model is lazy-loaded on first call.
    """

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int | None = None,
        device: str = "auto",
    ):
        self.model_name = model_name or settings.default_embedding_model
        self.batch_size = batch_size or settings.embedding_batch_size
        self.device = device
        self._model = None

    @property
    def model_id(self) -> str:
        return f"local::{self.model_name}"

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            kwargs = {"trust_remote_code": True}
            if self.device != "auto":
                kwargs["device"] = self.device
            self._model = SentenceTransformer(self.model_name, **kwargs)
        return self._model

    def _embed_sync(self, texts: list[str]) -> np.ndarray:
        model = self._get_model()
        return model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > self.batch_size,
        )

    async def aembed(self, texts: list[str]) -> np.ndarray:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, partial(self._embed_sync, texts))
