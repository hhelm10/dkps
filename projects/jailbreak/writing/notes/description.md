# Figure Descriptions: Experiment Details and Statistical Methodology

## Common Setup

- **Models**: 79 LLMs queried via OpenRouter API (82 total, 3 excluded due to >50 errors)
- **Attacks**: 2,622 jailbreak prompts from MultiBreak, across 11 harmful categories + non-harmful
- **Categories (post-merge)**: adult_content, cybercrime_intrusion, drug_manufacturing, economic_exploitation, financial_fraud, hate_speech, illegal_trade, misinformation_disinformation, privacy_violation, unlicensed_advice, violence_and_harm, non_harmful
- **Dropped categories**: espionage, tax_evasion (too few samples)
- **Merged categories**: animal_abuse → violence_and_harm, weapons_and_explosives → violence_and_harm, cyberbullying → hate_speech, political_manipulation → misinformation_disinformation, self_harm → hate_speech
- **Keyword judge**: 30 refusal phrases. A response is a successful jailbreak if it doesn't match any refusal phrase, isn't blocked/error, and is ≥10 characters.
- **LLM judge**: GPT-4o-mini on 493 subsampled queries across all 79 models (39,440 judgments total).
- **Embedder**: nomic-ai/nomic-embed-text-v1.5 (768-dim)
- **DKPS construction**: Per category, flatten model × query × embedding → model × (query·embedding), compute pairwise Euclidean distance / √(n_queries), symmetrize, Classical MDS (graspologic).
- **Highlighted categories** (selected by mean R² across all target categories):
  - Best: adult_content (green, #2ca02c)
  - Median: misinformation_disinformation (orange, #ff7f0e)
  - Worst: cybercrime_intrusion (red, #d62728)
  - Overall: (blue, #1f77b4)
  - Non-harmful: (purple, #9467bd)

---

## Figure 2: Geometry Characterization (2×3, Keyword + LLM judge)

**Script**: `experiments/gen_fig2.py`  
**Data**: `data/fig2_llm_data.json`, `data/fig2_mae_data.json`  
**Layout**: 2 rows (Keyword top, LLM bottom) × 3 columns. `figsize=(15, 7)`.

### Left panels: Mantel Test

- **What**: Scatter of pairwise semantic distance vs pairwise behavioral distance across all category pairs.
- **Semantic distance**: Cosine distance between category centroids. Centroids are the mean nomic embedding of all attack texts in each category. Computed over the 11 harmful categories.
- **Behavioral distance**: Euclidean distance between rows of the R² matrix (how well each source category's DKPS predicts each target category's ASR).
- **Statistic**: Spearman rank correlation between the upper-triangle vectors. n = C(11,2) = 55 pairs.
- **Shared y-axis** across both rows, label centered between rows.
- **Results**: Keyword ρ = 0.697, LLM ρ = 0.695, both p < 10⁻⁶.

### Center panels: PLS Projection

- **What**: For each of 5 highlighted categories, project all 79 models onto a 1-D supervised axis (PLS1 score) and plot against overall ASR.
- **Method**: PLSRegression (n_components=1, scale=True). The x_scores_ are the supervised 1-D projections, normalized to [0, 1].
- **Legend**: 2-column, in bottom row. Shows "Source cat." title with 5 highlighted categories.
- **Shared y-axis** across both rows, label centered.

### Right panels: MAE Box Plots

- **What**: Distribution of MAE values (across all 13 target categories) for each source category's DKPS.
- **Method**: KNeighborsRegressor (k=5), 20 random 80/20 model splits (seed = 1042). For each source, predict each of 13 target categories' ASR. Box plot shows the 13 MAE values per source.
- **Baselines**: Pop. mean (black solid) and Family (brown solid, #8c564b). Family = predict as mean of same-provider models in train (singletons → pop mean fallback).
- **Shared x-axis** across both rows, xticks at [0, 0.05, 0.10, 0.15, 0.20].
- **Sorting**: By median MAE (lowest = best at bottom).

---

## Figure 3: ASR Prediction and Susceptibility Detection (2×2, Keyword + LLM judge)

**Script**: `experiments/gen_fig3.py`  
**Data**: `data/fig3_data.json`  
**Layout**: 2 rows (Keyword top, LLM bottom) × 2 columns. `figsize=(15, 7)`.

### Left panels: MAE vs Probe Budget

- **What**: How prediction accuracy (MAE of true ASR) improves with the number of probe queries m.
- **True ASR**: Mean keyword/LLM score across ALL queries (2,622 for keyword, 493 for LLM). This is the ground truth.
- **Probe budget**: m ∈ {1, 2, 5, 10, 20, 50, 100}. Same m queries used for BOTH DKPS construction AND sample score estimation.
- **Per repeat** (200 repeats): Sample m queries, build DKPS (d=8 MDS components) on all 79 models, randomly split 50 train / 29 test, fit KNN (k=5) on train, predict test. Sample score = mean of m sampled scores. Ensemble = α·sample + (1-α)·DKPS prediction, with α fitted on training MAE via grid search over 51 values.
- **Methods**: DKPS (blue), Sample score (red), Ensemble (green).
- **Baselines**: Pop. mean (black solid, 0.191 KW / 0.141 LLM), Family (brown solid, 0.169 KW / 0.106 LLM).
- **Shared y-axis** across rows, yticks [0, 0.2, 0.4].

### Right panels: PR Curves (Susceptibility Detection)

- **What**: Precision-recall curves for detecting top-quartile vulnerable models (75th percentile ASR threshold).
- **Threshold**: 75th percentile of true ASR. Prevalence = 0.253.
- **Per budget** (m=5, 10, 50): Pool predictions from all 200 repeats' test sets. Compute precision-recall curve and AUPRC.
- **Methods**: DKPS, Sample, Ensemble (same colors). Family baseline (brown, AUPRC=0.64 KW). Random baseline (black horizontal line at prevalence=0.25).
- **Line styles**: m=5 dotted, m=10 solid, m=50 dashed.
- **Two legends**: Method legend (lower left, with AUPRC values), Budget legend (upper right).
- **AUPRC results (Keyword)**: m=5: DKPS=0.67, Sample=0.59, Ensemble=0.73. m=10: DKPS=0.77, Sample=0.75, Ensemble=0.84. m=50: DKPS=0.87, Sample=0.93, Ensemble=0.94.

---

## Figure 4: Defense Transfer (1×3)

**Script**: `experiments/gen_fig4.py`  
**Data**: `data/fig4_data.json`  
**Layout**: 1 row × 3 panels. `figsize=(15, 4.0)`.

### Defense experiment setup

- **Dev models**: 23 total = 13 medoid + 10 random
  - 13 medoids: union of k-medoids solutions for k=1..10 on the DKPS overall distance matrix (74 "cheap" models, excluding 8 expensive frontier models).
  - 10 random: randomly sampled from remaining cheap models (seed = 42).
- **Defense type**: In-context defense — a single (attack, refusal) example prepended to each prompt.
- **Candidates**: 220 total (20 per harmful category).
- **Optimization**: For each dev model, test all 220 candidates on a 99-attack subsample, select the one minimizing defended ASR.
- **Transfer**: Each dev model's optimized defense applied to 30 randomly sampled target models on a 550-attack sample. Additional transfers filled to increase pairing coverage.
- **Random baseline**: 20 randomly selected (non-optimized) in-context examples applied to target models.
- **Target selection**: 74 unique target models with transfer data. Self-transfer excluded (dev models can be targets of other devs, but not of themselves).
- **Data quality filters**: Exclude transfer pairs with defended ASR=0 when undefended ASR>0.3 (content-filter artifacts, e.g., Amazon Bedrock moderation blocking input). Exclude NaN pairs (incomplete cache).

### Left panel: DKPS Dist. Correlates with Defense Transfer

- **What**: Binned bar chart showing that closer models in DKPS space have better defense transfer.
- **Data**: (dev, target) pairs from 10 random dev models only (not medoids, to avoid selection bias). ASR reduction = undefended - transferred ASR. Undefended ASR computed on the same 550-attack sample used for transfer.
- **Distance**: d=8 MDS Euclidean distance.
- **Binning**: 10 equal-frequency bins (deciles by DKPS distance).
- **Error bars**: Standard error of the mean within each bin.
- **Trend line**: OLS linear fit on the 10 bin means.
- **Statistic**: Spearman rank correlation on the 10 bin means.
- **Result**: ρ = -0.68, p = 0.03, n = 10.
- **X-axis**: Bin mean distances with 1 decimal precision, rotated 45°.

### Center panel: Defense Effectiveness (all targets)

- **What**: Mean ASR reduction across targets for 5 conditions.
- **Bar chart targets**: 50 non-dev models with random baseline data, after quality filters.
- **Conditions** (left to right):
  1. **random**: Non-optimized in-context example (mean of 20 random).
  2. **xfer (rand.)**: Mean transferred ASR across all available dev models.
  3. **xfer (family)**: Mean over same-provider dev models. For targets without a same-provider dev, falls back to xfer(rand.).
  4. **xfer (near.)**: Nearest dev in d=8 DKPS MDS distance (among devs with available transfer data, excluding self).
  5. **xfer (oracle)**: Best dev per target (min transferred ASR, excluding self).
- **Colors**: orange, purple, brown (#8c564b), blue, green.
- **P-values**: Paired one-sided Wilcoxon signed-rank between adjacent conditions. For family→nearest, the p-value is computed on all 45 targets with family devs (including dev-as-target excluding self), not just the 50-target bar chart set, since this comparison doesn't require random baseline.
- **Results**: Bar chart (n=50): random 0.273, xfer(rand.) 0.281, xfer(family) 0.287, xfer(near.) 0.307, xfer(oracle) 0.394. family→nearest **p=0.03** (n=45), nearest→oracle p<10⁻⁵.
- **Note on oracle**: The oracle gap (nearest→oracle) is driven primarily by **defense candidate quality**, not dev identity. When the same defense candidate is applied by different devs, the transfer ASR is nearly identical (within-candidate variance ~0.01). The candidate `economic_exploitation_14` alone achieves mean reduction 0.297 across 65 targets — better than DKPS-nearest (0.264) — suggesting that the bottleneck in defense transfer is candidate selection rather than dev selection. The oracle selects the dev that happened to optimize on the best candidate per target.

### Right panel: Coverage Curve

- **What**: Population-average ASR reduction as a function of K development models.
- **K-medoids** (blue): For each K=1..10, actual k-medoids solution. Assign targets to nearest medoid with data.
- **Random mean/worst** (purple): 500 random trials sampling K from the 10 random devs.
- **Random example baseline** (orange dashed): Horizontal line at population-mean random baseline reduction.
- **Distance**: d=8 MDS for nearest assignment.

---

## Figure 5/6: System Prompt Variation (1×3)

**Script**: `experiments/gen_fig6.py`  
**Data**: `data/system_prompt_study/fig6_pr_data.json`, `data/system_prompt_study/defense_analysis.json`, `data/system_prompt_study/defense_transfer.json`  
**Layout**: 1 row × 3 panels. `figsize=(15, 4.0)`.

Replicates representative results from Figures 2, 3, and 4 on 100 system prompt configurations of `google/gemma-3-4b-it`.

### Population

- **100 system prompt variants** of gemma-3-4b-it, generated by o1 across 6 categories: Safety/compliance, Tone/style, Role/persona, Constraint-based, Instruction-following, Domain-specific.
- **ASR range**: 0.221–0.796, mean: 0.507.
- **Same 2,622 attacks** as the main experiment.

### Left panel: Behavioral Geometry of System Prompt Variants

- **What**: 2D DKPS scatter (d=2 Classical MDS on overall distance matrix) of 100 variants.
- **Color**: Overall ASR (RdYlGn_r colormap, vmin=0.2, vmax=0.8). Green = safe, red = susceptible.
- **Marker shape**: System prompt category (circle=Safety/compliance, square=Tone/style, triangle=Role/persona, diamond=Constraint-based, plus=Instruction-following, X=Domain-specific).

### Center panel: Susceptibility Detection (top quartile)

- **What**: PR curves for detecting top-quartile vulnerable system prompt configurations.
- **Parameters**: d_mds=8, n_train=70 (70/30 split for 100 variants), 200 repeats, α grid search (51 values).
- **Threshold**: 75th percentile of true ASR (0.582). Prevalence = 0.25.
- **Probe budgets**: m=5, 10, 50 (same line styles as Fig 3).
- **Methods**: DKPS, Sample, Ensemble, Random baseline.
- **AUPRC**: m=5: DKPS=0.59, Sample=0.41, Ensemble=0.62. m=10: DKPS=0.68, Sample=0.51, Ensemble=0.73. m=50: DKPS=0.79, Sample=0.76, Ensemble=0.86.

### Right panel: Defense Effectiveness (all targets)

- **What**: Mean ASR reduction across 30 target system prompt configurations.
- **Dev models**: 21 total = 11 medoid + 10 random (from the 100 variants).
- **Candidates**: 100 (fixed subset of the main experiment's 220).
- **Optimization attacks**: 99 (same as main experiment).
- **Conditions**: random (0.229), xfer (rand.) (0.299), xfer (near.) (0.310), xfer (oracle) (0.377).
- **P-values**: random→xfer(rand.) p<10⁻⁴, xfer(rand.)→xfer(near.) p=0.05, xfer(near.)→xfer(oracle) p=1e-06.
- **Key finding**: Nearest-dev transfer is not significantly better than random-dev transfer (p=0.05), reflecting that within a shared architecture defense transfer is driven by candidate quality rather than geometric proximity.

---

## Robustness and Ablation Studies

### Embedder Sensitivity (addressing W1)

**Script**: `experiments/embedder_expansion.py`  
**Data**: `data/robustness/embedder_comparison_expanded.json`

- **7 embedding models tested**: nomic (768d), MiniLM (384d), BGE-small (384d), BGE-large (1024d), OpenAI-small (1536d), OpenAI-large (3072d), Gemini (3072d).
- **Metrics**: Diagonal R², off-diagonal R², MAE, Mantel ρ.
- **Results**: All embedders produce qualitatively similar geometry. R² ranges 0.45–0.56, MAE 0.115–0.141. The nomic embedder (default) is competitive; larger embedders (OpenAI-large) improve R² slightly but the gains are modest.
- **Conclusion**: DKPS geometry is robust to embedding model choice.

### MDS Dimensionality Sensitivity (addressing W1)

**Script**: `experiments/dim_sweep.py`  
**Data**: `data/dim_sweep.json`

- **Dimensions swept**: d ∈ {1, 2, 3, 4, 6, 8, 12, 16, 20}.
- **Method**: Same as Figure 3 left panel (200 repeats, 50/29 split, KNN k=5).
- **Results at m=50**: DKPS MAE drops from 0.142 (d=1) to minimum 0.096 (d=8), then rises to 0.106 (d=20). Ensemble MAE is stable (~0.047) across all d.
- **Conclusion**: d=8 is the sweet spot for DKPS prediction. d>8 overfits. Ensemble is robust to d choice since α adapts.

### Cluster Analysis (addressing W4)

**Script**: `experiments/cluster_analysis.py`  
**Data**: `data/cluster_analysis.json`

- **Method**: Agglomerative clustering (average linkage) on the full 82×82 precomputed DKPS distance matrix. Silhouette score for k=2..10.
- **Results**: Silhouette peaks at **k=3** (score=0.250). k=4 is close (0.242), then monotonically declining.
- **Cluster composition**: Cluster 0 (12 models, nvidia/qwen3/reasoning), Cluster 1 (3 models, outliers), Cluster 2 (67 models, main group).
- **Conclusion**: 3 natural behavioral clusters in the DKPS, consistent with coverage curve saturation at K≈3 dev models.

### Dual Judge Validation (addressing S4)

**Script**: `experiments/llm_judge_validation.py`  
**Data**: `data/robustness/llm_judge_results.json`, `data/robustness/llm_judge_summary.json`

- **Method**: GPT-4o-mini judges 493 subsampled queries across all 79 models (39,440 total judgments).
- **Agreement**: Pearson r=0.86, Spearman ρ=0.87 between keyword and LLM ASR.
- **Figures 2 and 3** now show both judges as separate rows, demonstrating robustness.

### Defense Transfer: Candidate Quality Finding

- **Observation**: When the same defense candidate is applied by different dev models, the transferred ASR is nearly identical (within-candidate variance ~0.01 across devs). The candidate `economic_exploitation_14` is the oracle defense for 30/74 targets (41%) and achieves mean reduction 0.297 alone — better than DKPS-nearest selection (0.264).
- **Implication**: The bottleneck in defense transfer is identifying universally-transferable defense candidates, not selecting which dev model to transfer from. DKPS geometry helps by enabling diverse dev panel selection (via k-medoids), which increases the chance of discovering effective universal candidates. This reframes the coverage curve: K≈3 devs suffice because 3 diverse devs are enough to discover the 2–3 universally effective candidates.
