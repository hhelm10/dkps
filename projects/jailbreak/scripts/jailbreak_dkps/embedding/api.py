"""Embedding via OpenAI-compatible API."""

import asyncio

import numpy as np
from openai import AsyncOpenAI, RateLimitError, APITimeoutError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
from tqdm.asyncio import tqdm

from ..config import settings
from .base import Embedder


class OpenAIEmbedder(Embedder):
    """
    Embedder using the OpenAI embeddings API (or any compatible endpoint).
    Handles chunking, concurrency, and retries.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        base_url: str | None = None,
        api_key: str | None = None,
        chunk_size: int = 2048,
        max_concurrency: int = 10,
    ):
        self.model = model
        self.chunk_size = chunk_size
        self._max_concurrency = max_concurrency
        self._client = AsyncOpenAI(
            api_key=api_key or settings.openai_api_key,
            base_url=base_url,
            timeout=settings.api_timeout_seconds,
        )

    @property
    def model_id(self) -> str:
        return f"openai_embed::{self.model}"

    async def aembed(self, texts: list[str]) -> np.ndarray:
        chunks = [
            texts[i : i + self.chunk_size]
            for i in range(0, len(texts), self.chunk_size)
        ]
        sem = asyncio.Semaphore(self._max_concurrency)

        @retry(
            retry=retry_if_exception_type((RateLimitError, APITimeoutError)),
            wait=wait_exponential(multiplier=1, min=1, max=60),
            stop=stop_after_attempt(settings.max_retries),
        )
        async def _embed_chunk(chunk_idx, chunk):
            async with sem:
                response = await self._client.embeddings.create(
                    model=self.model, input=chunk
                )
                embeddings = [item.embedding for item in response.data]
                return chunk_idx, np.array(embeddings)

        tasks = [_embed_chunk(i, c) for i, c in enumerate(chunks)]
        results = [None] * len(chunks)
        for coro in tqdm(
            asyncio.as_completed(tasks),
            total=len(tasks),
            desc="Embedding chunks",
            disable=len(tasks) <= 1,
        ):
            idx, emb = await coro
            results[idx] = emb

        return np.concatenate(results)
