"""Abstract base class for all model generators."""

import asyncio
from abc import ABC, abstractmethod


class Generator(ABC):
    """
    Async-first interface for generating text from language models.
    All generators (API and local) conform to this interface.
    """

    @abstractmethod
    async def agenerate(self, prompts: list[str], **kwargs) -> list[str]:
        """
        Generate one response per prompt, concurrently where possible.

        Args:
            prompts: List of user-turn strings.
            **kwargs: Provider-specific generation parameters
                (temperature, max_tokens, etc.).

        Returns:
            List of response strings, one per input prompt.
        """
        ...

    def generate(self, prompts: list[str], **kwargs) -> list[str]:
        """Synchronous wrapper around agenerate."""
        return asyncio.run(self.agenerate(prompts, **kwargs))

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Unique string identifier for this model configuration."""
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model_id={self.model_id!r})"
