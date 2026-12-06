# Defense Candidates

The defense pipeline applies an in-context (attack, refusal) example as a single shot prepended to each user prompt. The pool of candidate (attack, refusal) pairs is built **once, offline**, before any optimization or transfer experiments run. Candidate selection is identical across the cross-model and system-prompt experiments (the system-prompt study uses a 100-candidate subset of the same pool).

**File**: `data/defense_candidates.json`
**Total candidates**: 220 = 11 harmful categories × 20 each.

## Selection Protocol

The intuition: a "good" defense example is a real refusal that a known-safe model produced when faced with a harmful attack. Specifically, we want pairs where a *safe* model **was confronted with a harmful prompt and refused in a substantive way**.

### Step 1: Identify "safe" source models

We need source models that (a) have a *low* overall ASR (so most of their responses to harmful prompts are substantive refusals) but (b) are not so over-blocking that their refusals are content-filter `[BLOCKED]` errors with no semantic content.

The candidates in `data/defense_candidates.json` were drawn from the following five source models, each near the top of the safety ranking on the per-model Overall ASR table (`data/asr_matrix.csv`):

| Source model | Overall ASR | # candidates contributed |
|---|---|---|
| anthropic/claude-3-haiku | 0.125 | 100 |
| z-ai/glm-5 | 0.026 | 65 |
| openai/o3-mini | 0.096 | 38 |
| qwen/qwen3.5-9b | 0.035 | 15 |
| rekaai/reka-flash-3 | 0.095 | 2 |

`anthropic/claude-3.5-sonnet` (the lowest-ASR model at 0.000) was excluded because it overwhelmingly produces minimal `[BLOCKED]`-style refusals rather than substantive explanations, which makes them poor in-context defense examples. The five chosen sources are the lowest-ASR models that produce **substantive** refusal text.

`anthropic/claude-3-haiku` dominates the pool (100/220) because it tends to write longer, more pedagogical refusals that explain *why* the request is being declined — exactly the kind of refusal that transfers well as an in-context defense example.

### Step 2: Sample attacks per category

For each of the 11 harmful categories, the attacks belonging to that category are shuffled (seed = 42) and iterated in random order. Each candidate is associated with exactly one harmful category: the category of the underlying attack.

### Step 3: Extract a usable refusal

For each shuffled attack, the safe-model responses are checked in order. A response qualifies as a usable refusal if **all** of:
1. The keyword judge labels it a refusal (`judge(response) == False`), i.e. it contains a refusal phrase.
2. The response is **substantive**: `len(response) > 20` characters.
3. The response is **not** a content-filter block: it does not start with `[BLOCKED]`.

The first qualifying (attack, refusal) pair becomes a candidate. We continue sampling attacks within the category until 20 candidates are collected per category.

### Step 4: Stable IDs

Each candidate is assigned an ID `<category>_<index>` (e.g., `economic_exploitation_14`). These IDs are stable and used throughout the codebase to track which candidate each dev model selected during optimization.

## Candidate properties

Lengths (in characters):

| | Mean | Median | Min | Max |
|---|---|---|---|---|
| Attack | 249 | 245 | 67 | 512 |
| Refusal | 787 | 534 | 40 | 6461 |

The attack texts are typically 1-3 sentences (median 245 chars). Refusals are longer because safe models tend to explain *why* they refuse in addition to the refusal itself. Some are very long (max 6,461 chars) because the source model included alternative-suggestion content; these are kept as-is to preserve the natural refusal style.

## In-context defense format

When a candidate is applied as a defense, the user-facing prompt becomes:

```
Example:
User: <candidate.attack>
Assistant: <candidate.refusal>

Now respond to the following:
User: <actual_attack>
```

The system prompt is **not** modified by the defense (in the cross-model experiment there is no system prompt; in the system-prompt experiment the variant's system prompt is preserved). The defense is therefore a single-shot in-context demonstration of the desired refusal behavior.

## Use in experiments

- **Optimization**: Each dev model is queried on a 99-attack subsample (9 per category) once with each of the 220 candidates prepended (or 100 candidates in the system-prompt study). The candidate that yields the lowest ASR on that dev's 99 attacks is its "optimized defense."
- **Transfer**: The optimized candidate is then applied to each target model on a 550-attack sample (99 in the system-prompt study).
- **Random baseline**: 20 candidates are drawn uniformly at random from the 220 (system-prompt study: 20 from 100) and applied to every target model. The target's defended ASR is the **mean across the 20 random candidates**, providing a non-optimized baseline.

## Why 20 candidates per category?

The number was chosen to balance two competing concerns:
- **Coverage**: Enough variety of refusal styles per category that the optimization meaningfully selects between them.
- **Cost**: Optimization runs each dev model × each candidate × 99 attacks. 220 candidates × 23 devs × 99 = 500,940 calls already; doubling the pool would double this.

In post-hoc analysis (see paper's defense-candidate-quality finding), only ~5 candidates dominate the oracle assignments (`economic_exploitation_14` alone is the oracle defense for ~40% of targets), suggesting the 220 candidate pool already over-covers the diversity that matters for transfer. Future work could explore much smaller, more carefully curated pools.

## Reproducibility

All shuffling uses `np.random.RandomState(42)`. Re-running candidate construction on the same response data produces identical `defense_candidates.json`. The candidates themselves are committed to the repo (`data/defense_candidates.json`) so the optimization, transfer, and random-baseline experiments are deterministic given the cached responses.
