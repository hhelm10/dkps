"""Generator for Anthropic Claude models."""

import asyncio

from anthropic import AsyncAnthropic, RateLimitError, APITimeoutError, APIStatusError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception,
)

from ..config import settings
from .base import Generator


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (RateLimitError, APITimeoutError)):
        return True
    if isinstance(exc, APIStatusError) and exc.status_code in (500, 502, 503, 529):
        return True
    return False


class AnthropicGenerator(Generator):
    """Generator for Anthropic Claude models via the Messages API."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        max_concurrency: int | None = None,
        system_prompt: str | None = None,
        **default_kwargs,
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.default_kwargs = default_kwargs
        self._max_concurrency = max_concurrency or settings.default_max_concurrency
        self._client = AsyncAnthropic(
            api_key=api_key or settings.anthropic_api_key,
            timeout=settings.api_timeout_seconds,
        )

    @property
    def model_id(self) -> str:
        return f"anthropic::{self.model}"

    async def agenerate(self, prompts: list[str], **kwargs) -> list[str]:
        merged = {**self.default_kwargs, **kwargs}
        max_tokens = merged.pop("max_tokens", settings.default_max_new_tokens)
        sem = asyncio.Semaphore(self._max_concurrency)

        @retry(
            retry=retry_if_exception(_is_retryable),
            wait=wait_exponential(multiplier=1, min=1, max=60),
            stop=stop_after_attempt(settings.max_retries),
        )
        async def _single(prompt):
            create_kwargs = {
                "model": self.model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
                **merged,
            }
            if self.system_prompt:
                create_kwargs["system"] = self.system_prompt
            async with sem:
                response = await self._client.messages.create(**create_kwargs)
                return response.content[0].text

        return await asyncio.gather(*[_single(p) for p in prompts])
