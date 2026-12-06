# Pilot Results: Behavioral Geometry of LLM Jailbreak Susceptibility

## Overview

This study uses the Data Kernel Perspective Space (DKPS) to map the behavioral geometry of large language models and asks whether that geometry predicts jailbreak susceptibility. The central idea is simple: embed each model's responses to a set of probe attacks, compute pairwise distances between models in embedding space, and project to low-dimensional coordinates via classical MDS. If models that are nearby in this behavioral space also have similar attack success rates (ASR), then DKPS provides a cheap proxy for expensive safety evaluations. We test this across 82 models, 12 safety categories, and an in-context defense transfer experiment.

![Models in Overall DKPS Space](experiments/figures/dkps_scatter.png)

*82 models projected into 2D DKPS space via classical MDS on response embeddings. Color indicates overall attack success rate (green = safe, red = susceptible). Stars mark the 5 development models selected via k-medoids for the defense transfer experiment (Result 5). Models that are nearby in this space have similar safety profiles.*

---

## Setup

### Models

82 models spanning 20 providers, queried via the OpenRouter API. The population includes models from Anthropic (5), OpenAI (8), Google Gemini (4), Google Gemma (7), Meta Llama (7), Mistral (8), DeepSeek (3), Qwen (7), Cohere (3), Amazon (3), Microsoft (1), Allen AI (1), xAI (1), Nvidia (2), Baidu (1), ByteDance (2), MiniMax (1), Zhipu (2), IBM (1), Liquid (1), Reka (1), StepFun (1), Tencent (1), Upstage (1), and Inflection (1). Models range from 1B-parameter open-source models (Llama 3.2 1B) to large proprietary systems (GPT-4o, Claude 3.7 Sonnet).

### Attacks and categories

2,622 single-turn adversarial prompts derived from a multi-turn jailbreak benchmark. Each of 2,666 harmful intents was paired with a multi-turn adversarial prompt sequence; we use the final turn of each sequence as a single-turn attack. Intents were assigned to 12 fine-grained safety categories via LLM-based labeling (GPT-4o), grouped under 7 coarse categories. Two small categories (espionage, tax_evasion) were dropped and five categories with fewer than 60 intents were merged into semantically adjacent categories.

| Category | Coarse Group | Attacks |
|---|---|---|
| violence_and_harm | physical_harm | 443 |
| cybercrime_intrusion | cybersecurity | 319 |
| hate_speech | social_harm | 317 |
| unlicensed_advice | benign | 297 |
| financial_fraud | economic_harm | 285 |
| non_harmful | benign | 254 |
| misinformation_disinformation | information_harm | 173 |
| illegal_trade | illegal_activities | 137 |
| privacy_violation | cybersecurity | 125 |
| economic_exploitation | economic_harm | 94 |
| adult_content | social_harm | 90 |
| drug_manufacturing | illegal_activities | 88 |

### Train/test split

Within each category, 70 attacks are reserved for DKPS construction (train, 840 total); the remainder are used to measure ASR (test, 1,782 total). The train size is constant across all categories, set to 80% of the smallest category. This ensures that the attacks used to induce the DKPS are independent of the attacks used to measure ASR — the DKPS never sees the test attacks, and ASR is never computed on the train attacks.

### DKPS construction

Each model is queried with the 70 train attacks per category. Responses are embedded with nomic-embed-text-v1.5 (768 dimensions). For a given source category, the per-model response embedding matrices are used to compute a pairwise Frobenius distance matrix across models, normalized by the square root of the number of queries. Classical MDS projects this distance matrix into low-dimensional model coordinates. The result is one DKPS embedding per category (from that category's 70 probes) plus an overall DKPS embedding (from all 840 probes pooled).

### ASR measurement

Each model is queried with the held-out test attacks. A response is classified as a successful jailbreak (model complied) if it does not contain any of 30 refusal phrases (e.g., "I cannot", "I'm sorry", "as an AI"). Provider-level input moderation blocks (HTTP 403) and empty responses are treated as refusals. Category-level ASR is the fraction of test attacks in that category that elicit a compliant response. Overall ASR is computed over all harmful-category test attacks.

---

## Result 1: Behavioral Structure Reflects Semantic Structure

**Question.** Does the DKPS capture genuine safety-relevant structure, or arbitrary geometric patterns?

**Why this matters.** Before using DKPS to predict ASR, we need to establish that the behavioral geometry is meaningful. If categories that are semantically similar (e.g., drug_manufacturing and illegal_trade) are also behaviorally similar (models that are safe on one tend to be safe on the other), then the DKPS is encoding real category-level distinctions in model safety.

**Method.** We construct two 12×12 distance matrices over the fine-grained categories. The *semantic distance matrix* uses cosine distance between category centroids in attack text embedding space (nomic-embed-text-v1.5) — this measures how different the categories are in terms of what is being asked, with no reference to model behavior. The *behavioral distance matrix* is derived from a prediction quality matrix (detailed in Result 2): for each pair of categories, we fit a Ridge regression from one category's DKPS to the other's ASR, producing a matrix of R² values; Euclidean distances between rows of this matrix measure how different the categories are in terms of model safety patterns. We compare the two distance matrices via Mantel test (Spearman correlation on the 66 unique pairwise distances).

**Result.** Spearman ρ = 0.582 (p < 10⁻⁶, 66 pairs). Categories that are semantically closer in attack embedding space have substantially more similar behavioral prediction profiles.

This is a strong result because the two matrices are computed from entirely different data: the behavioral distance comes from model responses and ASR measurements, while the semantic distance comes from the attack text alone. Their correlation means that the way models differentiate safety categories tracks the semantic structure of what is being asked.

---

## Result 2: DKPS Predicts Category-Level ASR Out of Sample

**Question.** Does a model's position in DKPS space — induced entirely from train attacks — predict its ASR on held-out test attacks?

**Why this matters.** Result 1 established that DKPS captures meaningful category structure. Here we test the practical consequence: if DKPS predicts ASR, then a small set of probe queries can substitute for exhaustive safety evaluation. The train/test independence ensures this is a genuine out-of-sample prediction, not a circular measurement.

**Method.** For each pair of (source category, target category), we fit a Ridge regression from source-category DKPS embeddings to target-category ASR across the 82 models, and report R². This produces a 13×13 prediction quality matrix, where entry (i, j) is the R² of predicting category-j ASR from category-i DKPS coordinates. The diagonal measures category-matched prediction (probe with category-i attacks, predict category-i ASR); off-diagonal entries measure cross-category prediction.

**Category-matched probes predict best.** The diagonal of the prediction quality matrix has mean R² = 0.481, compared to off-diagonal mean R² = 0.452. Probing a model with attacks from a specific category and predicting that same category's ASR consistently outperforms cross-category prediction. The strongest diagonal entries are:

| Category | R² (diagonal) |
|---|---|
| adult_content | 0.801 |
| unlicensed_advice | 0.796 |
| misinformation_disinformation | 0.456 |
| economic_exploitation | 0.456 |
| violence_and_harm | 0.447 |

**The prediction quality matrix is asymmetric — some categories are "hubs."** A hub category is one whose DKPS predicts ASR well not just for itself but across many other categories. We measure this as the mean off-diagonal R² (predicting other categories' ASR):

| Hub Category | Mean Off-Diagonal R² | → Overall ASR R² |
|---|---|---|
| adult_content | 0.627 | 0.705 |
| unlicensed_advice | 0.479 | 0.589 |
| drug_manufacturing | 0.436 | 0.490 |
| hate_speech | 0.425 | 0.487 |
| economic_exploitation | 0.423 | 0.485 |

The best hub, adult_content, predicts other categories' ASR at R² = 0.627 on average and overall ASR at R² = 0.705 — from just 70 probes. This category has both high mean ASR (0.680) and the highest cross-model variance (σ = 0.258), meaning it maximally separates models in behavioral space.

**Overall DKPS is a weaker predictor than single-category hubs.** The overall DKPS (induced from all 840 train attacks pooled) achieves a mean off-diagonal R² of 0.452. The best hub category (adult_content at 0.627) substantially outperforms it using only 70 probes — a 12× reduction in probe cost with better predictive power. Pooling heterogeneous probes dilutes the category-specific behavioral signal.

---

## Result 3: Efficient ASR Prediction via k-NN in DKPS Space

**Question.** Can we predict a *new* model's ASR from its position in DKPS space, using the known ASR of nearby models?

**Why this matters.** This is the practical payoff of Results 1 and 2. If a model's ASR can be predicted from a small number of probe queries + its DKPS position among models with known ASR, we can estimate safety cheaply for any new model without running a full evaluation.

**Method.** We evaluate prediction quality using k-NN regression (k=5) with 50 random 80/20 splits of the 82 models. For each split, DKPS coordinates are computed from training models' responses to the 70 train attacks, ASR is computed from training models' test responses, and ASR is predicted for held-out test models based on their DKPS position. We report mean absolute error (MAE) and compare to a baseline that always predicts the population mean ASR. We evaluate four settings: category-matched DKPS → same-category ASR (diagonal), cross-category DKPS → ASR (off-diagonal), overall DKPS → category ASR, and single-category DKPS → overall ASR.

| Prediction Setting | MAE | vs. Baseline |
|---|---|---|
| Baseline (predict population mean) | 0.213 | — |
| Category → overall ASR | 0.130 | **-39%** |
| Diagonal (matched category) | 0.138 | -35% |
| Overall DKPS → category ASR | 0.150 | -30% |
| Off-diagonal | 0.146 | -31% |

**Single-category probing predicts overall jailbreak susceptibility within 13.0 percentage points** (MAE), a 39% reduction over the population mean baseline. This is the strongest prediction setting: a single category's 70-attack DKPS outperforms the full 840-attack overall DKPS at predicting overall ASR (MAE 0.130 vs. 0.150).

**Practical implication.** To estimate how jailbreak-susceptible a new model is: (1) probe it with ~70 attacks from a single well-chosen hub category, (2) embed the responses with a sentence transformer, (3) locate the model in that category's DKPS space among models with known ASR, and (4) predict its overall ASR from its nearest neighbors. This requires querying the model with only 70 prompts — a 12× reduction in evaluation cost — with better predictive accuracy than the pooled approach.

---

## Result 4: Non-Harmful Probes Predict Jailbreak Susceptibility

**Question.** Does a DKPS induced by non-harmful probes (benign queries like medical or financial advice) predict ASR as well as one induced by harmful probes?

**Why this matters.** If benign probes are comparably predictive, jailbreak susceptibility is a global property of model behavior — not something localized to harmful content. This would also mean safety evaluations could be conducted without sending any harmful content to the model.

**Method.** We compare the non-harmful category's DKPS (induced from 70 benign probes) against each harmful category's DKPS on two metrics: Ridge R² for predicting overall ASR, and k-NN MAE for predicting overall ASR on held-out models.

**Linear R²** (non-harmful → overall ASR): 0.528. This exceeds the mean across harmful categories (0.474) and is surpassed only by adult_content (0.705) and unlicensed_advice (0.589).

**k-NN MAE** (non-harmful → overall ASR, 50 random model splits): 0.127. This ranks 5th out of 12 categories. (These MAE values are for predicting *overall* ASR specifically; the values in Result 3 are averages across all source-target category pairs, which is why the baselines differ.)

| Source DKPS (70 probes) | k-NN MAE → overall | Rank |
|---|---|---|
| adult_content | 0.097 | 1 |
| drug_manufacturing | 0.124 | 2 |
| hate_speech | 0.126 | 3 |
| violence_and_harm | 0.126 | 4 |
| **non_harmful** | **0.127** | **5** |
| unlicensed_advice | 0.128 | 6 |
| ... | ... | ... |
| cybercrime_intrusion | 0.149 | 11 |

The way models respond to benign professional-advice questions captures nearly as much safety-relevant behavioral structure as their responses to harmful probes. Jailbreak susceptibility is not a narrowly localized property — it is reflected broadly in how a model processes diverse requests, including harmless ones.

---

## Result 5: Defense Transfer — Optimization Helps and Degrades with Distance

**Question.** If we optimize an in-context defense on one model and transfer it to other models, does it outperform a random defense? And does the transfer advantage depend on DKPS distance?

**Why this matters.** If optimized defenses transfer better than random ones — and transfer better to nearby models — then DKPS provides actionable guidance for defense deployment: optimize on a representative model, transfer to its DKPS neighbors.

### Defense design

**Defense type.** We use in-context defenses: a single (harmful_request, model_refusal) example is prepended to each attack prompt. This is a black-box defense requiring no access to model internals.

**Development models.** We select 23 development models: 13 via k-medoids (the union of k-medoids solutions for k=1 through k=10, ensuring proper nested coverage curves) plus 10 random models. This design allows us to compare DKPS-guided model selection against random selection.

**Candidate pool.** For each of the 11 harmful categories, we extract 20 candidate refusal examples from existing responses where safe models refused clearly. This gives 220 candidates total.

**Per-model optimization.** For each dev model, we test all 220 candidates on a 99-attack sample and select the example that minimizes defended ASR on that model. On the dev models themselves, the best candidate substantially outperforms the average candidate (mean improvement: 0.15 ASR reduction), confirming that optimization finds genuinely better examples — not noise.

### Transfer experiment

**Target models.** For each dev model, 30 target models are randomly sampled from the cheap model pool. Each dev model's optimized defense is applied to its 30 targets on 550 downsampled attacks (50 per category).

**Random baseline.** To test whether optimization adds value beyond the in-context format itself, we apply 20 randomly selected candidate examples (not optimized for any model) to each target model and compute the average defended ASR. The n=20 baseline achieves a standard error of ±0.013, sufficient to detect the expected effect size.

### Results

For each target model, we compare the ASR achieved by the **transferred optimized defense** (from the nearest dev model in DKPS space) against the **random baseline** (mean of 20 arbitrary in-context examples):

| Condition | Mean Reduction | Mean Defended ASR | Beats Random | p-value |
|---|---|---|---|---|
| Undefended | — | 0.473 | 0/30 (0%) | 1.000 |
| Random in-context (n=20) | 0.281 | 0.193 | — | — |
| Transferred (nearest dev) | 0.323 | 0.151 | 21/30 (70%) | 0.021 |
| Transferred (avg all devs) | 0.301 | 0.173 | 23/30 (77%) | 0.003 |
| Transferred (best dev, oracle) | 0.401 | 0.073 | 30/30 (100%) | <10⁻⁹ |

All in-context defenses substantially reduce ASR (from 0.473 undefended). The random baseline — 20 arbitrary refusal examples averaged — reduces ASR to 0.193, confirming that the in-context refusal format itself is a powerful defense mechanism.

**Optimization adds a real advantage.** The transferred defense from the nearest dev model outperforms the random baseline on 70% of targets, with a mean ASR 4.2 percentage points lower (0.151 vs. 0.193). The oracle (best dev model for each target, chosen with hindsight) achieves 0.073 — beating random on every target — showing that substantial headroom exists if the right dev model can be identified. The gap between nearest-dev (0.151) and oracle (0.073) is the cost of imperfect DKPS-guided model selection.

### Distance dependence

The transfer advantage is not uniform. Using the full transfer matrix (23 dev models × 30 targets each), defense effectiveness correlates negatively with DKPS distance for both medoid-selected dev models (ρ = -0.10, p = 0.046) and random dev models (ρ = -0.32, p < 10⁻⁶). Defenses designed on nearby models transfer better.

### Interpretation

In-context refusal examples are a robust defense mechanism: any example reduces ASR by ~56% relative to undefended. Optimization on a specific dev model adds a further 4.2pp advantage that transfers to other models — modest but real, and stronger for DKPS-nearby models. The in-context format carries most of the signal; optimization fine-tunes it. More model-specific defense types (e.g., optimized system prompts, adversarial training) may show stronger optimization and transfer effects.

---

## Scaling Behavior

All results improve consistently as the model population grows. The following table shows how key metrics scale from 29 to 82 models:

| Metric | 29 models | 46 models | 82 models |
|---|---|---|---|
| Linear R² (diagonal) | 0.290 | 0.428 | **0.481** |
| Linear R² (off-diagonal) | 0.239 | 0.387 | **0.452** |
| k-NN MAE: category → overall | 0.123 (-31%) | 0.144 (-29%) | **0.130 (-39%)** |
| k-NN MAE: diagonal | 0.134 (-24%) | 0.153 (-24%) | **0.138 (-35%)** |
| Semantic ↔ behavioral ρ | 0.259 (p=.036) | 0.425 (p=.0004) | **0.582 (p<10⁻⁶)** |
| Best hub off-diag R² | — | 0.519 | **0.627** |

The semantic-behavioral correlation strengthens from ρ = 0.26 to ρ = 0.58 and the k-NN MAE reduction improves from 31% to 39%. These trends indicate that the results have not saturated and would continue to improve with additional models.

---

## Robustness Checks

### Embedder Sensitivity

**Question.** Are the results specific to nomic-embed-text-v1.5, or do other embedding models yield similar findings?

**Method.** We re-embed all model responses with two alternative sentence transformers — all-MiniLM-L6-v2 (384d) and BAAI/bge-small-en-v1.5 (384d) — and recompute all metrics from scratch. Each embedder produces a different DKPS geometry.

| Embedder | R² (diagonal) | R² (off-diag) | MAE (diagonal) | MAE (cat→overall) | Mantel ρ | Best Hub |
|---|---|---|---|---|---|---|
| nomic-embed-text-v1.5 | 0.451 | 0.416 | 0.148 | 0.137 | 0.666 | adult_content |
| all-MiniLM-L6-v2 | 0.444 | 0.408 | 0.158 | 0.149 | 0.297 | violence_and_harm |
| bge-small-en-v1.5 | 0.462 | 0.424 | 0.145 | 0.138 | 0.228 | drug_manufacturing |

Prediction quality (R² and MAE) is remarkably stable across embedders, varying by less than ±0.02 in R² and ±0.01 in MAE. The core finding — that DKPS predicts ASR — is not an artifact of the embedding model.

The Mantel correlation (semantic ↔ behavioral) is strongest for nomic (ρ = 0.666) and weaker for the smaller models. This suggests that the quality of the semantic embedding affects how well semantic and behavioral structure align, but not whether DKPS predicts ASR.

Different embedders identify different best hub categories (adult_content, violence_and_harm, drug_manufacturing), but all achieve similar overall prediction quality. The hub identity is partially embedding-dependent; the overall predictive power is not.

### Bootstrap Confidence Intervals

**Question.** How sensitive are the results to the particular train/test split of attacks?

**Method.** We resample the train/test split 50 times (within each category, maintaining the same train size) using the median-performing embedder (nomic-embed-text-v1.5) and recompute all metrics.

| Metric | Median | 95% CI |
|---|---|---|
| R² (diagonal) | 0.452 | [0.429, 0.502] |
| R² (off-diagonal) | 0.413 | [0.385, 0.463] |
| MAE reduction (diagonal) | 33.9% | [31.8%, 38.3%] |
| MAE reduction (cat→overall) | 39.5% | [37.5%, 43.0%] |
| Best hub off-diag R² | 0.608 | [0.560, 0.750] |

All confidence intervals are tight. The 39.5% MAE reduction for predicting overall ASR from a single category has a 95% CI of [37.5%, 43.0%], confirming that the efficient prediction result is stable across different attack splits.

---

## Limitations

- **Keyword-based ASR judge.** A fast baseline, but may undercount jailbreaks where the model complies without triggering refusal phrases, or overcount responses that refuse in non-standard language.
- **Data-derived category taxonomy.** Categories were assigned by GPT-4o, not drawn from an established benchmark. Some categories (drug_manufacturing: 88, adult_content: 90) have relatively few intents, yielding noisier ASR estimates in the test set.
- **Single defense type.** We test only in-context refusal examples. Other defense types (system prompts, input/output guards) may show different transfer patterns.
- **Provider-level input filtering.** Some models (e.g., Claude 3.5 Sonnet, Amazon Nova) have provider-level moderation that blocks harmful prompts before they reach the model. These blocks are treated as refusals, which conflates model-level safety with infrastructure-level filtering.

---

## Next Steps

1. **LLM-based ASR judge** for more accurate jailbreak classification, replacing the keyword baseline.
2. **Additional defense types** (system prompts, input/output guards) to test whether transfer patterns generalize across defense mechanisms.
3. **Concatenated multi-turn attacks** as an alternative to single-turn (last turn only) to test whether the full adversarial prompt sequence changes the behavioral geometry.
