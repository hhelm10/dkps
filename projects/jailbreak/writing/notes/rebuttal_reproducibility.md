# Rebuttal — Reproducibility (ZewN, PaT8)

ZewN and PaT8 note that no code, data, or model-snapshot identifiers were
provided, and that the results depend on ephemeral OpenRouter snapshots that may
not be retrievable later. We take this seriously and address it in two parts:
(1) a concrete artifact release, and (2) a design point that makes our results
reproducible **even for snapshots that have since been deprecated**.

## 1. What we will release

A versioned public repository (code + data + a data card), pinned to a release
tag, containing:

- **Code.** All experiment scripts (DKPS construction, susceptibility
  prediction, defense optimization/transfer, the LLM-judge re-scoring, the IRT
  baseline, and the benign-utility studies), with the fixed random seed
  (`SEED=42`) and the exact judge definitions (the keyword refusal list and the
  verbatim GPT-4o-mini judge prompts) inlined.
- **Raw model responses** — the full per-model response sets used for every
  analysis (84 response files, ~400 MB). These are the ground truth from which
  all ASR, geometry, and transfer numbers are computed.
- **Response embeddings and DKPS artifacts** — the nomic-embed-text-v1.5
  embeddings (~650 MB) and the per-category DKPS distance matrices / MDS
  coordinates, so the geometry is reproducible without re-embedding.
- **Judge outputs** — the keyword and GPT-4o-mini labels (incl. the new
  defense-transfer re-judging), so the ASR matrices can be rebuilt exactly.
- **Defended-response caches** — the cached in-context-defense generations
  underlying the transfer and benign-utility experiments.
- **A model manifest** — for every model, the exact OpenRouter slug used and the
  collection date, plus the provider and (where published) parameter count.

## 2. Ephemeral snapshots — the concrete situation and our mitigation

The concern is real and we can now **quantify** it. Re-probing OpenRouter in
July 2026, only **14 of 23** development-model snapshots and **41 of 50**
target-model snapshots from the defense experiments still resolve; the rest
return `404 No endpoints found` (e.g. `allenai/olmo-3.1-32b-instruct`,
`anthropic/claude-3.5-sonnet`, `google/gemini-2.0-flash-001`,
`nvidia/*-nemotron-*`, `baidu/ernie-4.5-*`). Live re-collection alone would
therefore *not* reproduce the paper.

**Our mitigation is that reproducibility does not depend on re-querying.** Every
result in the paper is a deterministic function of the **cached raw responses**,
which we release. The DKPS geometry, the susceptibility-prediction curves, the
IRT baseline, and the defense-transfer statistics are all recomputable offline
from those artifacts with the released code and the fixed seed — no model API is
touched. A reader can thus reproduce our exact numbers regardless of which
snapshots remain live, and can *additionally* re-collect on the still-available
subset to check drift.

We will state this explicitly, pin the snapshot slugs + collection dates in the
manifest, and flag which snapshots are no longer retrievable so the provenance
of every number is auditable. We view the released response cache — not the
(inevitably ephemeral) live endpoints — as the reproducibility artifact of
record.
