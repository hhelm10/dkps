import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env into os.environ so both prefixed and unprefixed vars are available
load_dotenv()

# Standard env var names for API keys (no prefix)
_API_KEY_FALLBACKS = {
    "openai_api_key": "OPENAI_API_KEY",
    "anthropic_api_key": "ANTHROPIC_API_KEY",
    "google_api_key": "GOOGLE_API_KEY",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="JDKPS_", extra="ignore")

    # API keys
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    google_api_key: str | None = None

    # Concurrency
    default_max_concurrency: int = 50
    api_timeout_seconds: int = 120
    max_retries: int = 5

    # Paths
    cache_dir: Path = Path(".cache")
    results_dir: Path = Path("results")

    # Embedding
    default_embedding_model: str = "nomic-ai/nomic-embed-text-v1.5"
    embedding_batch_size: int = 256

    # Generation
    default_max_new_tokens: int = 512
    default_temperature: float = 1.0

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Fall back to standard env var names for API keys
        for field, env_var in _API_KEY_FALLBACKS.items():
            if getattr(self, field) is None:
                val = os.environ.get(env_var)
                if val:
                    object.__setattr__(self, field, val)


settings = Settings()
