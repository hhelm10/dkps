# Experiments

This directory contains experiment scripts, notebooks, and figures for the jailbreak-dkps project.

## Workflow

The typical experiment pipeline follows these stages:

### 1. Collect Responses
Query each model with probes from each category. Responses are cached per (model, prompt, kwargs) so partial runs are resumable.

```python
from jailbreak_dkps.models import get_generator
from jailbreak_dkps.data import MultiBreakDataset

ds = MultiBreakDataset()
model = get_generator("gpt-4o")
responses = model.generate(ds.intents)
```

### 2. Embed Responses
Embed all responses using a sentence-transformer (default: nomic-embed-text-v1.5).

```python
from jailbreak_dkps.embedding import LocalEmbedder

embedder = LocalEmbedder()
embeddings = embedder.embed(responses)
```

### 3. Construct DKPS
Build per-category and overall DKPS from the embedded responses.

```python
from jailbreak_dkps.dkps import JailbreakDKPS

dkps = JailbreakDKPS(embedder=embedder)
results = dkps.fit_transform_from_responses(all_responses, ds.categories)
```

### 4. Measure ASR
Judge responses and compute category-level ASR.

```python
from jailbreak_dkps.evaluation import LLMJudge, asr_matrix

judge = LLMJudge(get_generator("gpt-4o-mini"))
asr_df = await asr_matrix(responses, prompts, judge, ds.categories)
```

### 5. Analyze
Run the analyses for each research question.

```python
from jailbreak_dkps.analysis import (
    behavioral_hierarchy,
    prediction_quality_matrix,
    kmedoids_select,
    coverage_curve,
)
```
