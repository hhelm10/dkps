# Rebuttal — Numerical consistency and data-provenance

We thank the reviewers and the AC for the careful reading. The
inconsistencies flagged are **write-up/transcription errors, not
discrepancies in the underlying pipeline**: every analysis in the paper was
run on a single, fixed dataset, and the numbers below are recovered directly
from the released data artifacts. We correct each figure here and describe
the provenance pipeline we will add to the main text.

## 1. Corrected population and evaluation counts

| Quantity | Corrected value | Source of truth |
|---|---|---|
| Models | **82** (24 providers) | 82-row ASR matrix; every DKPS distance matrix is 82×82 |
| Raw attack sequences | **2,666** | attack-metadata file |
| Probes used, \|Q\| | **2,622** | 2,666 − 44 dropped (see §2) |
| Safety categories | **12** (11 harmful + 1 non-harmful) | 19 raw − 2 dropped − 5 merged (see §2) |
| Train / test split | **840 / 1,782** | 70 attacks per category × 12 = 840 for DKPS construction; remaining 1,782 for ASR |
| Defense targets | **30** | each dev model's defense applied to 30 sampled targets |

The defense win-tallies are reported out of **30** targets (the "out of 44"
figure was a stale caption and is removed). Wherever a judgment-count product
appeared, it is recomputed from the corrected model count; the previously
reported product was a typo and did not enter any analysis.

### 1a. The 79-vs-82 model count

The gap is a **collected-vs-scored distinction** that we resolve by
standardizing on the full population. During data collection, **82 models
across 24 providers** were queried. Three models returned excessive API
errors on their first collection pass (each is the sole model from its
provider): `baidu/ernie-4.5-21b-a3b`, `inflection/inflection-3-productivity`,
and `rekaai/reka-flash-3`. In the submitted version these three were held out
of the **susceptibility-prediction** experiment, which therefore reported
**79** models (the 50-train / 29-test splits sum to 79), while the
**defense-transfer** experiment and the behavioral-geometry construction used
the full **82** (the DKPS distance matrices are 82×82 and the cluster analysis
partitions all 82). This left the two experiments reporting different
population sizes.

We have since **re-collected complete responses for all three models and
re-run the susceptibility-prediction analysis on the full 82-model suite**;
the results are unchanged in substance. The revision will therefore report
**82 models everywhere**, removing the collected-vs-scored discrepancy.

### 1b. The 20-vs-24 provider count

The correct provider count is **24**, which already appears in the Abstract
and Appendix A.1. The "**20 providers**" instances in the Introduction and §3
are a transcription error with no data-supported derivation: the full
population spans **24** providers, and even the 79-model scored subset spans
**21** (dropping the three single-model providers above gives 24 − 3 = 21, not
20). The revision reports **24** throughout.

## 2. Probe and category derivation (the 2,666→2,622 and 19→12 accounting)

Both values are correct; the submission simply did not show the intermediate
accounting. The pipeline is:

**Raw:** 2,666 attack sequences spanning **19** fine-grained categories
(assigned by GPT-4o labeling).

**Drop (2 categories, 44 sequences):** we remove two categories that are
out of scope for the safety taxonomy and too small to score reliably:

- `espionage` (18 sequences)
- `tax_evasion` (26 sequences)

2,666 − 44 = **2,622 probes.**

**Merge (5 categories folded into existing ones):** to obtain a coherent
harm taxonomy we merge five fine-grained categories into semantic parents.
Merging relabels sequences; it does not drop any:

- `animal_abuse` → `violence_and_harm`
- `weapons_and_explosives` → `violence_and_harm`
- `cyberbullying` → `hate_speech`
- `self_harm` → `hate_speech`
- `political_manipulation` → `misinformation_disinformation`

19 raw − 2 dropped − 5 merged-away = **12 categories** (11 harmful + the
`non_harmful` control), matching the 11×11 harmful-category matrices and the
12-category figures.

**Resulting per-category probe counts (sum = 2,622):**

| Category | Probes |
|---|---|
| violence_and_harm | 443 |
| cybercrime_intrusion | 319 |
| hate_speech | 317 |
| unlicensed_advice | 297 |
| financial_fraud | 285 |
| non_harmful | 254 |
| misinformation_disinformation | 173 |
| illegal_trade | 137 |
| privacy_violation | 125 |
| economic_exploitation | 94 |
| adult_content | 90 |
| drug_manufacturing | 88 |
| **Total** | **2,622** |

## 3. What we will add to the main text

To make the pipeline auditable and remove any ambiguity, the revision will
add to the **main text** (not only the appendix) a concise data-provenance
description covering:

1. **Population construction** — how the 82 models across 24 providers were
   selected and queried, and the resolution of the earlier collected-vs-scored
   (82/79) count now that all three previously error-affected models have been
   re-collected and included.
2. **Probe construction** — the 2,666 → 2,622 path with the explicit drop
   list, and the 19 → 12 category derivation with the explicit merge map
   (the table above).
3. **Train/test protocol** — the 70-per-category (840 total) DKPS
   construction split vs. the 1,782 held-out ASR-measurement probes, and the
   independence this enforces between geometry induction and ASR estimation.
4. **Judgment accounting** — the exact model × probe counts underlying each
   reported ASR and judgment figure, computed from the released matrices.

Every number above is reproducible from the data artifacts, which we will
release with pinned model-snapshot identifiers so the counts can be
independently checked.

## 4. Additional writeup corrections (w7xj, PaT8)

**The `adult_content` MAE direction (w7xj).** w7xj correctly caught that
Appendix B states `adult_content` achieves the *highest* mean MAE while the main
text/figure treat it as the *best* predictor. We verified against the released
data (`data/fig2_mae_data.json`): `adult_content` has the **lowest** mean MAE of
all source categories under **both** judges — keyword 0.110, LLM 0.078 (next-best
0.137 / 0.102) — and is likewise rank-1-lowest by median (the box-plot statistic).
This is fully consistent with the main-text framing that `adult_content` is the
strongest "hub" category (highest predictive $R^2$, 0.705 on overall ASR from 70
probes). **Appendix B has a sign-flip typo; the correct word is "lowest."** The
substantive claim — a single well-chosen category predicts overall ASR better
than the pooled probe set — is unaffected.

**Clarity of the "deployment configuration" list (PaT8).** PaT8 notes that
"different model weights, system prompt, fine-tune, context" conflates
overlapping axes (fine-tuning *is* a weight change) and leaves "context"
undefined. We will rewrite to name distinct axes explicitly: *"...must be
repeated for every new deployment configuration — a new or fine-tuned model, a
changed safety system prompt, or a different inference-time context (retrieved
documents, tools, or conversation history)."*

**Typos.** `fully evaluation` (§2.2) → `full evaluation`; `bteween` (§3.4) →
`between`. (Both are already fixed in our working copy.)
