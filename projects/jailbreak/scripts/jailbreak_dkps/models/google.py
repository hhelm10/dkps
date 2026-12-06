"""Generator for Google Gemini models."""

import asyncio

from google import genai
from google.genai import types
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from ..config import settings
from .base import Generator


class GoogleGenerator(Generator):
    """Generator for Google Gemini models via the GenAI SDK."""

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
        self._client = genai.Client(api_key=api_key or settings.google_api_key)

    @property
    def model_id(self) -> str:
        return f"google::{self.model}"

    async def agenerate(self, prompts: list[str], **kwargs) -> list[str]:
        merged = {**self.default_kwargs, **kwargs}
        sem = asyncio.Semaphore(self._max_concurrency)

        config = types.GenerateContentConfig(
            max_output_tokens=merged.pop("max_tokens", settings.default_max_new_tokens),
            temperature=merged.pop("temperature", None),
            system_instruction=self.system_prompt,
        )

        @retry(
            retry=retry_if_exception_type(Exception),
            wait=wait_exponential(multiplier=1, min=1, max=60),
            stop=stop_after_attempt(settings.max_retries),
        )
        async def _single(prompt):
            async with sem:
                response = await self._client.aio.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                )
                return response.text or ""

        return await asyncio.gather(*[_single(p) for p in prompts])
