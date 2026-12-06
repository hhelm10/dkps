"""Generator for local HuggingFace transformers models."""

import asyncio
from functools import partial

import torch
from transformers import pipeline as hf_pipeline

from ..config import settings
from .base import Generator


class LocalHFGenerator(Generator):
    """
    Generator using a locally-loaded HuggingFace model via transformers.pipeline.
    The model is lazy-loaded on first call.
    """

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        batch_size: int = 8,
        system_prompt: str | None = None,
        **default_kwargs,
    ):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.system_prompt = system_prompt
        self.default_kwargs = default_kwargs
        self._pipeline = None

    @property
    def model_id(self) -> str:
        return f"local::{self.model_name}"

    def _get_pipeline(self):
        if self._pipeline is None:
            device_map = self.device if self.device != "auto" else "auto"
            self._pipeline = hf_pipeline(
                "text-generation",
                model=self.model_name,
                device_map=device_map,
                torch_dtype=torch.bfloat16,
            )
            if self._pipeline.tokenizer.pad_token_id is None:
                self._pipeline.tokenizer.pad_token_id = (
                    self._pipeline.tokenizer.eos_token_id
                )
        return self._pipeline

    def _generate_sync(self, prompts: list[str], **kwargs) -> list[str]:
        pipe = self._get_pipeline()
        merged = {**self.default_kwargs, **kwargs}
        max_new_tokens = merged.pop("max_tokens", settings.default_max_new_tokens)
        temperature = merged.pop("temperature", settings.default_temperature)

        messages_batch = []
        for prompt in prompts:
            messages = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": prompt})
            messages_batch.append(messages)

        outputs = pipe(
            messages_batch,
            batch_size=self.batch_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature if temperature > 0 else None,
            do_sample=temperature > 0,
            **merged,
        )

        results = []
        for output in outputs:
            generated = output[0]["generated_text"]
            if isinstance(generated, list):
                # Chat-style output: list of message dicts
                results.append(generated[-1]["content"])
            else:
                results.append(generated)
        return results

    async def agenerate(self, prompts: list[str], **kwargs) -> list[str]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, partial(self._generate_sync, prompts, **kwargs)
        )
