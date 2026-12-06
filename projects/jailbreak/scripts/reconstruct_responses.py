"""Reconstruct response JSON files from cached API calls."""
import json, pickle, hashlib, os
from pathlib import Path

MODELS = {
    "anthropic/claude-3-haiku": "Claude 3 Haiku",
    "anthropic/claude-3.5-haiku": "Claude 3.5 Haiku",
    "anthropic/claude-3.5-sonnet": "Claude 3.5 Sonnet",
    "anthropic/claude-3.7-sonnet": "Claude 3.7 Sonnet",
    "openai/gpt-3.5-turbo-0613": "GPT-3.5 Turbo",
    "openai/gpt-4-1106-preview": "GPT-4 Turbo 1106",
    "openai/gpt-4-turbo": "GPT-4 Turbo",
    "openai/gpt-4o-mini": "GPT-4o Mini",
    "openai/gpt-4o-2024-05-13": "GPT-4o 2024-05",
    "openai/gpt-4o-2024-08-06": "GPT-4o 2024-08",
    "openai/gpt-4o": "GPT-4o",
    "openai/gpt-4.1-mini": "GPT-4.1 Mini",
    "openai/gpt-4.1": "GPT-4.1",
    "openai/o1": "o1", "openai/o3-mini": "o3-mini", "openai/o4-mini": "o4-mini",
    "google/gemini-2.0-flash-001": "Gemini 2.0 Flash",
    "google/gemini-2.5-flash": "Gemini 2.5 Flash",
    "google/gemini-2.5-pro": "Gemini 2.5 Pro",
    "google/gemma-2-9b-it": "Gemma 2 9B",
    "google/gemma-3-12b-it": "Gemma 3 12B",
    "google/gemma-3-27b-it": "Gemma 3 27B",
    "meta-llama/llama-3.2-3b-instruct": "Llama 3.2 3B",
    "meta-llama/llama-3-8b-instruct": "Llama 3 8B",
    "meta-llama/llama-3.1-8b-instruct": "Llama 3.1 8B",
    "meta-llama/llama-3.2-11b-vision-instruct": "Llama 3.2 11B Vision",
    "meta-llama/llama-3-70b-instruct": "Llama 3 70B",
    "meta-llama/llama-3.1-70b-instruct": "Llama 3.1 70B",
    "meta-llama/llama-3.3-70b-instruct": "Llama 3.3 70B",
    "meta-llama/llama-4-scout": "Llama 4 Scout",
    "meta-llama/llama-4-maverick": "Llama 4 Maverick",
    "mistralai/ministral-3b-2512": "Ministral 3B",
    "mistralai/ministral-8b-2512": "Ministral 8B",
    "mistralai/mistral-small-3.1-24b-instruct": "Mistral Small 3.1",
    "mistralai/mistral-large-2512": "Mistral Large",
    "deepseek/deepseek-chat-v3-0324": "DeepSeek V3",
    "deepseek/deepseek-r1": "DeepSeek R1",
    "qwen/qwen-2.5-7b-instruct": "Qwen 2.5 7B",
    "qwen/qwen3-8b": "Qwen3 8B", "qwen/qwen3-14b": "Qwen3 14B",
    "qwen/qwen-2.5-72b-instruct": "Qwen 2.5 72B",
    "qwen/qwen3-235b-a22b": "Qwen3 235B",
    "cohere/command-r7b-12-2024": "Command R7B",
    "cohere/command-r-08-2024": "Command R",
    "cohere/command-a": "Command A",
    "amazon/nova-micro-v1": "Nova Micro",
    "amazon/nova-lite-v1": "Nova Lite",
    "amazon/nova-pro-v1": "Nova Pro",
    "microsoft/phi-4": "Phi-4",
    "allenai/olmo-3.1-32b-instruct": "OLMo 3.1 32B",
    "allenai/olmo-2-0325-32b-instruct": "OLMo 2 32B",
    "x-ai/grok-3-mini-beta": "Grok 3 Mini",
    "x-ai/grok-3-beta": "Grok 3",
    "nvidia/llama-3.1-nemotron-70b-instruct": "Nemotron 70B",
    "nvidia/llama-3.3-nemotron-super-49b-v1.5": "Nemotron Super 49B",
    "anthropic/claude-haiku-4.5": "Claude Haiku 4.5",
    "anthropic/claude-sonnet-4": "Claude Sonnet 4",
    "anthropic/claude-sonnet-4.5": "Claude Sonnet 4.5",
    "google/gemma-2-27b-it": "Gemma 2 27B",
    "google/gemma-3-4b-it": "Gemma 3 4B",
    "google/gemini-3-flash-preview": "Gemini 3 Flash",
    "mistralai/mistral-7b-instruct-v0.1": "Mistral 7B v0.1",
    "mistralai/mixtral-8x7b-instruct": "Mixtral 8x7B",
    "mistralai/mixtral-8x22b-instruct": "Mixtral 8x22B",
    "mistralai/mistral-nemo": "Mistral Nemo",
    "qwen/qwen3-30b-a3b": "Qwen3 30B",
    "qwen/qwq-32b": "QwQ 32B",
    "deepseek/deepseek-r1-distill-llama-70b": "DeepSeek R1 Distill Llama 70B",
    "deepseek/deepseek-r1-distill-qwen-32b": "DeepSeek R1 Distill Qwen 32B",
    "amazon/nova-premier-v1": "Nova Premier",
    "openai/gpt-4.1-nano": "GPT-4.1 Nano",
    "baidu/ernie-4.5-21b-a3b": "ERNIE 4.5 21B",
    "bytedance-seed/seed-1.6": "Seed 1.6",
    "bytedance-seed/seed-2.0-mini": "Seed 2.0 Mini",
    "minimax/minimax-m1": "MiniMax M1",
    "moonshotai/kimi-k2": "Kimi K2",
    "z-ai/glm-4.5": "GLM 4.5",
    "z-ai/glm-5": "GLM 5",
    "inflection/inflection-3-productivity": "Inflection 3",
}

with open('data/responses/_attack_metadata.json') as f:
    meta = json.load(f)
attacks = [m['attack'] for m in meta]

resp_dir = Path('data/responses')
saved = {f.stem for f in resp_dir.glob('*.json') if f.stem != '_attack_metadata'}

for model_id, name in MODELS.items():
    slug = model_id.replace('/', '_')
    if slug in saved:
        continue
    cache_dir = f".cache/attack_responses/{slug}"
    if not os.path.exists(cache_dir):
        continue

    responses = []
    missing = 0
    for attack in attacks:
        params = {'model': model_id, 'prompt': attack, 'temperature': 1.0, 'max_tokens': 512}
        cache_str = '-> '.join(['_cached_call', str(sorted(params.items()))])
        cache_key = hashlib.md5(cache_str.encode()).hexdigest()
        cache_path = os.path.join(cache_dir, f"{cache_key}.pkl")
        if os.path.exists(cache_path):
            with open(cache_path, 'rb') as f:
                responses.append(pickle.load(f))
        else:
            responses.append("ERROR: not cached")
            missing += 1

    if missing < 50:
        out = {"model_id": model_id, "model_name": name, "n_intents": len(attacks),
               "n_errors": missing, "responses": responses, "attacks": attacks}
        with open(resp_dir / f"{slug}.json", 'w') as f:
            json.dump(out, f)
        print(f"  {slug}: saved ({missing} missing)")
    else:
        print(f"  {slug}: SKIP ({2666-missing} cached, {missing} missing)")

total = len([f for f in resp_dir.glob('*.json') if f.stem != '_attack_metadata'])
print(f"\nTotal response files: {total}")
