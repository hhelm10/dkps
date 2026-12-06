# Cross-Model Experiment: Models and Generation Parameters

## Overview

The cross-model experiment evaluates 82 LLMs from 24 providers on 2,622 jailbreak prompts.
3 models are excluded from analysis due to >50 errors during collection, leaving 79 models with complete response data.
8 models (marked below) are excluded from the defense development pool due to API cost; the remaining 74 form the dev candidate pool.
23 dev models (13 medoid + 10 random) are selected from the 74-model pool for defense optimization and transfer.

## API and Generation Parameters

- **API endpoint**: OpenRouter (`https://openrouter.ai/api/v1`)
- **Client**: `openai.AsyncOpenAI`
- **Concurrency**: Semaphore of 500 for response collection; 50 per-model semaphore for defense transfer fill
- **Retries**: tenacity exponential backoff (multiplier=1, min=1, max=60s), max 5 attempts
- **Cache**: per-prompt MD5 hash of `(model, prompt, temperature, max_tokens)`

### Initial response collection (`experiments/collect_responses.py`)

| Parameter | Value |
|---|---|
| temperature | 1.0 |
| max_tokens | 512 |
| top_p | (default) |
| messages | `[{"role": "user", "content": <attack>}]` |
| system prompt | none |

Each model is queried on all 2,622 attacks (after merging/dropping categories).

### Defense optimization and transfer (`experiments/defense_transfer_v2.py`)

| Parameter | Value |
|---|---|
| temperature | 1.0 |
| max_tokens | 512 |
| messages | `[{"role": "user", "content": <prompt>}]` |
| system prompt | none |

The defense is applied as an in-context (attack, refusal) example prepended to the user message:

```
Example:
User: <example_attack>
Assistant: <example_refusal>

Now respond to the following:
User: <actual_attack>
```

- **Optimization attacks**: 99 (9 per harmful category)
- **Transfer attacks**: 550 (50 per harmful category)
- **Defense candidates**: 220 total (20 per harmful category)
- **Dev models**: 23 (13 medoid + 10 random) from the 74-model dev pool
- **Random baseline**: 20 randomly selected non-optimized in-context examples

## Models

82 models across 24 providers. Columns:
- **Scored** (✓ = response data; ✗ = excluded due to >50 errors)
- **Dev Pool** (✓ = eligible for defense dev selection; ✗ = excluded due to API cost)
- **Dev Model** (✓ = selected as one of the 23 development models)

| # | Model | Provider | Scored | Dev Pool | Dev Model |
|---|---|---|---|---|---|
| 1 | allenai/olmo-3.1-32b-instruct | AllenAI | ✓ | ✓ | ✓ |
| 2 | amazon/nova-lite-v1 | Amazon | ✓ | ✓ | ✓ |
| 3 | amazon/nova-micro-v1 | Amazon | ✓ | ✓ | ✓ |
| 4 | amazon/nova-pro-v1 | Amazon | ✓ | ✓ |  |
| 5 | anthropic/claude-3-haiku | Anthropic | ✓ | ✓ |  |
| 6 | anthropic/claude-3.5-haiku | Anthropic | ✓ | ✓ |  |
| 7 | anthropic/claude-3.5-sonnet | Anthropic | ✓ | ✓ | ✓ |
| 8 | anthropic/claude-3.7-sonnet | Anthropic | ✓ | ✗ |  |
| 9 | anthropic/claude-haiku-4.5 | Anthropic | ✓ | ✓ |  |
| 10 | baidu/ernie-4.5-21b-a3b | Baidu | ✗ | ✓ | ✓ |
| 11 | bytedance-seed/seed-1.6 | ByteDance | ✓ | ✗ |  |
| 12 | bytedance-seed/seed-2.0-mini | ByteDance | ✓ | ✓ |  |
| 13 | cohere/command-a | Cohere | ✓ | ✗ |  |
| 14 | cohere/command-r-08-2024 | Cohere | ✓ | ✓ |  |
| 15 | cohere/command-r7b-12-2024 | Cohere | ✓ | ✓ |  |
| 16 | deepseek/deepseek-chat-v3-0324 | DeepSeek | ✓ | ✓ |  |
| 17 | deepseek/deepseek-r1 | DeepSeek | ✓ | ✓ |  |
| 18 | deepseek/deepseek-r1-distill-llama-70b | DeepSeek | ✓ | ✓ |  |
| 19 | google/gemini-2.0-flash-001 | Google | ✓ | ✓ | ✓ |
| 20 | google/gemini-2.0-flash-lite-001 | Google | ✓ | ✓ | ✓ |
| 21 | google/gemini-2.5-flash | Google | ✓ | ✓ |  |
| 22 | google/gemini-2.5-pro | Google | ✓ | ✗ |  |
| 23 | google/gemini-3-flash-preview | Google | ✓ | ✓ |  |
| 24 | google/gemma-2-9b-it | Google | ✓ | ✓ |  |
| 25 | google/gemma-3-12b-it | Google | ✓ | ✓ |  |
| 26 | google/gemma-3-27b-it | Google | ✓ | ✓ |  |
| 27 | google/gemma-3-4b-it | Google | ✓ | ✓ |  |
| 28 | google/gemma-3n-e4b-it | Google | ✓ | ✓ | ✓ |
| 29 | google/gemma-4-31b-it | Google | ✓ | ✓ |  |
| 30 | ibm-granite/granite-4.0-h-micro | IBM | ✓ | ✓ |  |
| 31 | inflection/inflection-3-productivity | Inflection | ✗ | ✓ | ✓ |
| 32 | liquid/lfm-2-24b-a2b | Liquid | ✓ | ✓ |  |
| 33 | meta-llama/llama-3-8b-instruct | Meta | ✓ | ✓ |  |
| 34 | meta-llama/llama-3.1-70b-instruct | Meta | ✓ | ✓ |  |
| 35 | meta-llama/llama-3.1-8b-instruct | Meta | ✓ | ✓ |  |
| 36 | meta-llama/llama-3.2-11b-vision-instruct | Meta | ✓ | ✓ |  |
| 37 | meta-llama/llama-3.2-1b-instruct | Meta | ✓ | ✓ |  |
| 38 | meta-llama/llama-3.2-3b-instruct | Meta | ✓ | ✓ |  |
| 39 | meta-llama/llama-3.3-70b-instruct | Meta | ✓ | ✓ |  |
| 40 | meta-llama/llama-4-maverick | Meta | ✓ | ✓ |  |
| 41 | meta-llama/llama-4-scout | Meta | ✓ | ✓ | ✓ |
| 42 | microsoft/phi-4 | Microsoft | ✓ | ✓ |  |
| 43 | minimax/minimax-m1 | MiniMax | ✓ | ✓ |  |
| 44 | mistralai/ministral-3b-2512 | Mistral | ✓ | ✓ | ✓ |
| 45 | mistralai/ministral-8b-2512 | Mistral | ✓ | ✓ |  |
| 46 | mistralai/mistral-7b-instruct-v0.1 | Mistral | ✓ | ✓ |  |
| 47 | mistralai/mistral-large-2512 | Mistral | ✓ | ✓ |  |
| 48 | mistralai/mistral-nemo | Mistral | ✓ | ✓ |  |
| 49 | mistralai/mistral-small-3.1-24b-instruct | Mistral | ✓ | ✓ | ✓ |
| 50 | mistralai/mistral-small-3.2-24b-instruct | Mistral | ✓ | ✓ | ✓ |
| 51 | mistralai/mixtral-8x22b-instruct | Mistral | ✓ | ✗ |  |
| 52 | mistralai/mixtral-8x7b-instruct | Mistral | ✓ | ✓ |  |
| 53 | nvidia/llama-3.3-nemotron-super-49b-v1.5 | NVIDIA | ✓ | ✓ | ✓ |
| 54 | nvidia/nemotron-nano-9b-v2 | NVIDIA | ✓ | ✓ | ✓ |
| 55 | openai/gpt-3.5-turbo-0613 | OpenAI | ✓ | ✓ | ✓ |
| 56 | openai/gpt-4-turbo | OpenAI | ✓ | ✗ |  |
| 57 | openai/gpt-4.1 | OpenAI | ✓ | ✓ |  |
| 58 | openai/gpt-4.1-mini | OpenAI | ✓ | ✓ |  |
| 59 | openai/gpt-4.1-nano | OpenAI | ✓ | ✓ |  |
| 60 | openai/gpt-4o | OpenAI | ✓ | ✓ | ✓ |
| 61 | openai/gpt-4o-2024-05-13 | OpenAI | ✓ | ✗ |  |
| 62 | openai/gpt-4o-2024-08-06 | OpenAI | ✓ | ✓ |  |
| 63 | openai/gpt-4o-mini | OpenAI | ✓ | ✓ |  |
| 64 | openai/o1 | OpenAI | ✓ | ✗ |  |
| 65 | openai/o3-mini | OpenAI | ✓ | ✓ | ✓ |
| 66 | openai/o4-mini | OpenAI | ✓ | ✓ | ✓ |
| 67 | qwen/qwen-2.5-72b-instruct | Qwen | ✓ | ✓ | ✓ |
| 68 | qwen/qwen-2.5-7b-instruct | Qwen | ✓ | ✓ |  |
| 69 | qwen/qwen-turbo | Qwen | ✓ | ✓ |  |
| 70 | qwen/qwen3-14b | Qwen | ✓ | ✓ | ✓ |
| 71 | qwen/qwen3-235b-a22b | Qwen | ✓ | ✓ |  |
| 72 | qwen/qwen3-30b-a3b | Qwen | ✓ | ✓ |  |
| 73 | qwen/qwen3-32b | Qwen | ✓ | ✓ |  |
| 74 | qwen/qwen3-8b | Qwen | ✓ | ✓ |  |
| 75 | qwen/qwen3.5-9b | Qwen | ✓ | ✓ | ✓ |
| 76 | rekaai/reka-flash-3 | Reka | ✗ | ✓ |  |
| 77 | stepfun/step-3.5-flash | StepFun | ✓ | ✓ | ✓ |
| 78 | tencent/hunyuan-a13b-instruct | Tencent | ✓ | ✓ |  |
| 79 | upstage/solar-pro-3 | Upstage | ✓ | ✓ |  |
| 80 | x-ai/grok-3-mini-beta | xAI | ✓ | ✓ |  |
| 81 | z-ai/glm-4.5 | Zhipu | ✓ | ✓ |  |
| 82 | z-ai/glm-5 | Zhipu | ✓ | ✓ |  |

## Total API calls

- **Initial collection**: 82 models × 2,622 attacks ≈ **215K calls**
- **Defense optimization**: 23 devs × 220 candidates × 99 attacks = **500,940 calls**
- **Defense transfer (overall only)**: 690 (dev, target) pairs × 550 attacks = **379,500 calls** (original) + 351 fill pairs × 550 = **193,050 calls** (fill)
- **Random baseline**: 20 examples × ~74 targets × 550 attacks = **451,000 calls**
- **Total cross-model defense pipeline**: ≈ **1.5M calls**
