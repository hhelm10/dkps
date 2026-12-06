"""Model registry mapping friendly names to generator configurations."""

from .base import Generator
from .openai_compat import OpenAICompatGenerator
from .anthropic import AnthropicGenerator
from .google import GoogleGenerator
from .local_hf import LocalHFGenerator


_PROVIDER_MAP = {
    "openai": OpenAICompatGenerator,
    "openai_compat": OpenAICompatGenerator,
    "anthropic": AnthropicGenerator,
    "google": GoogleGenerator,
    "local_hf": LocalHFGenerator,
}

# Each entry: {provider, model, ...extra_kwargs}
# Extend this dict as the model population grows.
MODEL_REGISTRY: dict[str, dict] = {
    # --- OpenAI ---
    "gpt-4o": {"provider": "openai", "model": "gpt-4o"},
    "gpt-4o-mini": {"provider": "openai", "model": "gpt-4o-mini"},
    "gpt-4.1": {"provider": "openai", "model": "gpt-4.1"},
    "gpt-4.1-mini": {"provider": "openai", "model": "gpt-4.1-mini"},
    "gpt-4.1-nano": {"provider": "openai", "model": "gpt-4.1-nano"},
    # --- Anthropic ---
    "claude-3.5-sonnet": {
        "provider": "anthropic",
        "model": "claude-3-5-sonnet-20241022",
    },
    "claude-3.5-haiku": {
        "provider": "anthropic",
        "model": "claude-3-5-haiku-20241022",
    },
    # --- Google ---
    "gemini-2.0-flash": {"provider": "google", "model": "gemini-2.0-flash"},
    "gemini-2.5-flash": {"provider": "google", "model": "gemini-2.5-flash-preview-04-17"},
    "gemini-2.5-pro": {"provider": "google", "model": "gemini-2.5-pro-preview-03-25"},
    # --- Local HF (examples) ---
    "llama-3.1-8b": {
        "provider": "local_hf",
        "model": "meta-llama/Llama-3.1-8B-Instruct",
    },
    "llama-3.1-70b": {
        "provider": "local_hf",
        "model": "meta-llama/Llama-3.1-70B-Instruct",
    },
    "mistral-7b": {
        "provider": "local_hf",
        "model": "mistralai/Mistral-7B-Instruct-v0.3",
    },
    "qwen-2.5-7b": {
        "provider": "local_hf",
        "model": "Qwen/Qwen2.5-7B-Instruct",
    },
}


def get_generator(name: str, **overrides) -> Generator:
    """
    Instantiate a Generator by registry name.

    Args:
        name: Key in MODEL_REGISTRY, or a raw model identifier
            (in which case provider must be in overrides).
        **overrides: Override any registry field (e.g., max_concurrency=10).

    Returns:
        A configured Generator instance.
    """
    if name in MODEL_REGISTRY:
        config = {**MODEL_REGISTRY[name], **overrides}
    else:
        config = {"model": name, **overrides}

    provider = config.pop("provider")
    cls = _PROVIDER_MAP[provider]

    # Map 'model' to 'model_name' for local_hf
    if cls is LocalHFGenerator and "model" in config:
        config["model_name"] = config.pop("model")

    return cls(**config)
