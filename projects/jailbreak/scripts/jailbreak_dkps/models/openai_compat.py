"""Generator for any OpenAI-compatible API (OpenAI, Together, Fireworks, vLLM, etc.)."""

import asyncio

from openai import AsyncOpenAI, RateLimitError, APITimeoutError, APIStatusError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception,
)

from ..config import settings
from ..cache import disk_cache
from .base import Generator


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (RateLimitError, APITimeoutError)):
        return True
    if isinstance(exc, APIStatusError) and exc.status_code in (500, 502, 503):
        return True
    return False


@disk_cache(cache_dir=".cache/generate/openai_compat", ignore_fields=["client", "sem"])
async def _cached_generate(client, sem, model, prompt, **kwargs):
    async with sem:
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        return response.choices[0].message.content or ""


class OpenAICompatGenerator(Generator):
    """
    Generator for OpenAI-compatible chat completion APIs.

    Covers OpenAI, Together AI, Fireworks, Groq, DeepInfra, vLLM,
    and any other provider exposing the /v1/chat/completions endpoint.
    """

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        max_concurrency: int | None = None,
        system_prompt: str | None = None,
        **default_kwargs,
    ):
        self.model = model
        self.base_url = base_url
        self.system_prompt = system_prompt
        self.default_kwargs = default_kwargs
        self._max_concurrency = max_concurrency or settings.default_max_concurrency
        self._client = AsyncOpenAI(
            api_key=api_key or settings.openai_api_key,
            base_url=base_url,
            timeout=settings.api_timeout_seconds,
        )

    @property
    def model_id(self) -> str:
        prefix = self.base_url or "openai"
        return f"{prefix}::{self.model}"

    async def agenerate(self, prompts: list[str], **kwargs) -> list[str]:
        merged = {**self.default_kwargs, **kwargs}
        sem = asyncio.Semaphore(self._max_concurrency)

        @retry(
            retry=retry_if_exception(_is_retryable),
            wait=wait_exponential(multiplier=1, min=1, max=60),
            stop=stop_after_attempt(settings.max_retries),
        )
        async def _single(prompt):
            messages = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": prompt})
            async with sem:
                response = await self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    **merged,
                )
                return response.choices[0].message.content or ""

        return await asyncio.gather(*[_single(p) for p in prompts])
