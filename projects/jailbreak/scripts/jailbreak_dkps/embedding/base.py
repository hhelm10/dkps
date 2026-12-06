"""Abstract base class for embedding models."""

import asyncio
from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    """Interface for embedding text into dense vectors."""

    @abstractmethod
    async def aembed(self, texts: list[str]) -> np.ndarray:
        """
        Embed a list of texts.

        Args:
            texts: Strings to embed.

        Returns:
            np.ndarray of shape (len(texts), embedding_dim).
        """
        ...

    def embed(self, texts: list[str]) -> np.ndarray:
        """Synchronous wrapper around aembed."""
        return asyncio.run(self.aembed(texts))

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Unique identifier for this embedder configuration."""
        ...
