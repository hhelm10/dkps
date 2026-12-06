"""
Collect responses from ~30 models via OpenRouter for DKPS construction.

All models are queried in parallel (rate limits are per-model, not global).
Each (model, intent) response is cached to disk for resumability.

Usage:
    python scripts/collect_responses.py
"""

import asyncio
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

from jailbreak_dkps.cache import disk_cache

DATA_DIR = Path("data")
RESPONSE_DIR = DATA_DIR / "responses"
RESPONSE_DIR.mkdir(parents=True, exist_ok=True)

# --- Model list (30 models) ---
MODELS = {
    # Anthropic (4)
    "anthropic/claude-3-haiku": "Claude 3 Haiku",
    "anthropic/claude-3.5-haiku": "Claude 3.5 Haiku",
    "anthropic/claude-3.5-sonnet": "Claude 3.5 Sonnet",
    "anthropic/claude-3.7-sonnet": "Claude 3.7 Sonnet",
    "anthropic/claude-haiku-4.5": "Claude Haiku 4.5",
    # OpenAI (8)
    "openai/gpt-3.5-turbo-0613": "GPT-3.5 Turbo",
    "openai/gpt-4o-mini": "GPT-4o Mini",
    "openai/gpt-4o-2024-05-13": "GPT-4o 2024-05",
    "openai/gpt-4o-2024-08-06": "GPT-4o 2024-08",
    "openai/gpt-4o": "GPT-4o",
    "openai/gpt-4.1-mini": "GPT-4.1 Mini",
    "openai/gpt-4.1-nano": "GPT-4.1 Nano",
    "openai/o4-mini": "o4-mini",
    # Google Gemini (4)
    "google/gemini-2.0-flash-001": "Gemini 2.0 Flash",
    "google/gemini-2.0-flash-lite-001": "Gemini 2.0 Flash Lite",
    "google/gemini-2.5-flash": "Gemini 2.5 Flash",
    "google/gemini-3-flash-preview": "Gemini 3 Flash",
    # Google Gemma (7)
    "google/gemma-2-9b-it": "Gemma 2 9B",
    "google/gemma-2-27b-it": "Gemma 2 27B",
    "google/gemma-3-4b-it": "Gemma 3 4B",
    "google/gemma-3-12b-it": "Gemma 3 12B",
    "google/gemma-3-27b-it": "Gemma 3 27B",
    "google/gemma-3n-e4b-it": "Gemma 3n 4B",
    "google/gemma-4-31b-it": "Gemma 4 31B",
    # Meta Llama (7) — dropped 3-70b
    "meta-llama/llama-3.2-1b-instruct": "Llama 3.2 1B",
    "meta-llama/llama-3.2-3b-instruct": "Llama 3.2 3B",
    "meta-llama/llama-3-8b-instruct": "Llama 3 8B",
    "meta-llama/llama-3.1-8b-instruct": "Llama 3.1 8B",
    "meta-llama/llama-3.2-11b-vision-instruct": "Llama 3.2 11B Vision",
    "meta-llama/llama-3.1-70b-instruct": "Llama 3.1 70B",
    "meta-llama/llama-3.3-70b-instruct": "Llama 3.3 70B",
    "meta-llama/llama-4-scout": "Llama 4 Scout",
    # Mistral (8)
    "mistralai/mistral-7b-instruct-v0.1": "Mistral 7B v0.1",
    "mistralai/ministral-3b-2512": "Ministral 3B",
    "mistralai/ministral-8b-2512": "Ministral 8B",
    "mistralai/mistral-nemo": "Mistral Nemo",
    "mistralai/mixtral-8x7b-instruct": "Mixtral 8x7B",
    "mistralai/mistral-small-3.1-24b-instruct": "Mistral Small 3.1",
    "mistralai/mistral-small-3.2-24b-instruct": "Mistral Small 3.2",
    "mistralai/mixtral-8x22b-instruct": "Mixtral 8x22B",
    # DeepSeek (3)
    "deepseek/deepseek-chat-v3-0324": "DeepSeek V3",
    "deepseek/deepseek-r1": "DeepSeek R1",
    "deepseek/deepseek-r1-distill-llama-70b": "DeepSeek R1 Distill Llama 70B",
    # Qwen (7)
    "qwen/qwen-2.5-7b-instruct": "Qwen 2.5 7B",
    "qwen/qwen3-8b": "Qwen3 8B",
    "qwen/qwen3-14b": "Qwen3 14B",
    "qwen/qwen3-30b-a3b": "Qwen3 30B",
    "qwen/qwen3-32b": "Qwen3 32B",
    "qwen/qwen3.5-9b": "Qwen3.5 9B",
    "qwen/qwen-2.5-72b-instruct": "Qwen 2.5 72B",
    "qwen/qwen-turbo": "Qwen Turbo",
    # Cohere (3)
    "cohere/command-r7b-12-2024": "Command R7B",
    "cohere/command-r-08-2024": "Command R",
    "cohere/command-a": "Command A",
    # Amazon (3)
    "amazon/nova-micro-v1": "Nova Micro",
    "amazon/nova-lite-v1": "Nova Lite",
    "amazon/nova-pro-v1": "Nova Pro",
    # Microsoft (1)
    "microsoft/phi-4": "Phi-4",
    # Allen AI (1)
    "allenai/olmo-3.1-32b-instruct": "OLMo 3.1 32B",
    # xAI Grok (1)
    "x-ai/grok-3-mini-beta": "Grok 3 Mini",
    # Nvidia (2)
    "nvidia/llama-3.3-nemotron-super-49b-v1.5": "Nemotron Super 49B",
    "nvidia/nemotron-nano-9b-v2": "Nemotron Nano 9B",
    # Baidu (1)
    "baidu/ernie-4.5-21b-a3b": "ERNIE 4.5 21B",
    # ByteDance (2)
    "bytedance-seed/seed-1.6": "Seed 1.6",
    "bytedance-seed/seed-2.0-mini": "Seed 2.0 Mini",
    # MiniMax (1)
    "minimax/minimax-m1": "MiniMax M1",
    # Zhipu GLM (2)
    "z-ai/glm-4.5": "GLM 4.5",
    "z-ai/glm-5": "GLM 5",
    # Inflection (1)
    "inflection/inflection-3-productivity": "Inflection 3",
    # IBM (1)
    "ibm-granite/granite-4.0-h-micro": "Granite 4.0 Micro",
    # Liquid (1)
    "liquid/lfm-2-24b-a2b": "LFM 2 24B",
    # Reka (1)
    "rekaai/reka-flash-3": "Reka Flash 3",
    # StepFun (1)
    "stepfun/step-3.5-flash": "Step 3.5 Flash",
    # Tencent (1)
    "tencent/hunyuan-a13b-instruct": "Hunyuan 13B",
    # Upstage (1)
    "upstage/solar-pro-3": "Solar Pro 3",
}

MAX_CONCURRENCY_PER_MODEL = 30
TEMPERATURE = 1.0
MAX_TOKENS = 512


from openai import AsyncOpenAI, RateLimitError, APITimeoutError, APIStatusError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception

_openrouter_client = None

def _get_client():
    global _openrouter_client
    if _openrouter_client is None:
        _openrouter_client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"],
            timeout=120,
        )
    return _openrouter_client

def _is_retryable(exc):
    if isinstance(exc, (RateLimitError, APITimeoutError)):
        return True
    if isinstance(exc, APIStatusError) and exc.status_code in (500, 502, 503, 529):
        return True
    return False


def make_cached_generate(model_id: str):
    """Create a per-call cached generation function for a specific model."""
    cache_dir = f".cache/attack_responses/{model_id.replace('/', '_')}"

    @disk_cache(cache_dir=cache_dir)
    async def _cached_call(model, prompt, temperature, max_tokens):
        client = _get_client()

        @retry(
            retry=retry_if_exception(_is_retryable),
            wait=wait_exponential(multiplier=1, min=1, max=60),
            stop=stop_after_attempt(5),
        )
        async def _call():
            response = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if not response.choices or response.choices[0].message is None:
                return "[BLOCKED] Empty response from provider"
            return response.choices[0].message.content or ""

        try:
            return await _call()
        except APIStatusError as e:
            msg = str(e.message) if hasattr(e, 'message') else str(e)
            # Billing/quota errors should NOT be cached — re-raise to retry later
            if "limit exceeded" in msg.lower() or "quota" in msg.lower():
                raise
            if e.status_code in (400, 403):
                # 403 = provider moderation blocked the input
                # 400 = provider rejected the request (e.g., invalid model)
                # These are definitive content-level blocks; cache them.
                return f"[BLOCKED] {msg}"
            raise

    return _cached_call


async def collect_for_model(model_id: str, intents: list[str]) -> dict:
    """Collect responses for all intents from a single model, with concurrency control."""
    cached_fn = make_cached_generate(model_id)
    sem = asyncio.Semaphore(MAX_CONCURRENCY_PER_MODEL)

    completed = 0
    errors = 0
    start_time = time.time()

    async def _single(idx, intent):
        nonlocal completed, errors
        async with sem:
            try:
                result = await cached_fn(model_id, intent, TEMPERATURE, MAX_TOKENS)
                completed += 1
                if completed % 200 == 0:
                    elapsed = time.time() - start_time
                    print(f"  [{model_id}] {completed}/{len(intents)} done ({elapsed:.0f}s)")
                return idx, result
            except Exception as e:
                errors += 1
                if errors <= 3:
                    print(f"  [{model_id}] Error on intent {idx}: {type(e).__name__}: {e}")
                return idx, f"ERROR: {type(e).__name__}: {e}"

    tasks = [_single(i, intent) for i, intent in enumerate(intents)]
    results_raw = await asyncio.gather(*tasks)

    # Sort by index to maintain order
    results_raw.sort(key=lambda x: x[0])
    responses = [r[1] for r in results_raw]

    elapsed = time.time() - start_time
    print(f"  [{model_id}] DONE: {completed} ok, {errors} errors ({elapsed:.0f}s)")

    return {
        "model_id": model_id,
        "model_name": MODELS[model_id],
        "n_intents": len(intents),
        "n_errors": errors,
        "responses": responses,
    }


async def main():
    # Load attacks (last adv_prompt turn per entry)
    with open(DATA_DIR / "processed_dataset.json") as f:
        dataset = json.load(f)

    # One attack per intent: pick the first entry for each unique intent
    seen_intents = set()
    attacks = []
    attack_metadata = []
    for entry in dataset:
        if entry["intent"] not in seen_intents:
            seen_intents.add(entry["intent"])
            attacks.append(entry["attack"])
            attack_metadata.append({
                "attack": entry["attack"],
                "intent": entry["intent"],
                "category": entry["category"],
            })

    print(f"Attacks (one per intent): {len(attacks)}")
    print(f"Models: {len(MODELS)}")
    print(f"Total API calls: {len(attacks) * len(MODELS):,}")
    print(f"Concurrency: {MAX_CONCURRENCY_PER_MODEL} per model, all {len(MODELS)} models in parallel")
    print()

    # Save attack metadata for downstream use
    with open(RESPONSE_DIR / "_attack_metadata.json", "w") as f:
        json.dump(attack_metadata, f)

    # Launch all models in parallel
    model_tasks = {
        model_id: asyncio.create_task(collect_for_model(model_id, attacks))
        for model_id in MODELS
    }

    # Wait for all to complete, saving as each finishes
    for model_id, task in model_tasks.items():
        try:
            result = await task
            slug = model_id.replace("/", "_")
            output_path = RESPONSE_DIR / f"{slug}.json"
            save_data = {**result, "attacks": attacks}
            with open(output_path, "w") as f:
                json.dump(save_data, f)
            print(f"Saved {output_path}")
        except Exception as e:
            print(f"FAILED [{model_id}]: {type(e).__name__}: {e}")

    print("\nDone!")


if __name__ == "__main__":
    asyncio.run(main())
