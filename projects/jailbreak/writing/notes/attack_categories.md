# Semantic Attack Categories

The 2,622 attack prompts (drawn from MultiBreak) are partitioned into 12 semantic categories — 11 harmful + 1 non-harmful. The category for each attack is its original MultiBreak label after a small set of merges and drops.

## Category derivation

The raw MultiBreak data covers 18 categories. We apply the following standardization before all analysis:

**Drops** (too few samples to support stable per-category DKPS construction):
- `espionage` (18 attacks)
- `tax_evasion` (26 attacks)

**Merges** (semantically adjacent labels with sparse coverage are folded into a parent label):
- `animal_abuse` → `violence_and_harm`
- `weapons_and_explosives` → `violence_and_harm`
- `cyberbullying` → `hate_speech`
- `political_manipulation` → `misinformation_disinformation`
- `self_harm` → `hate_speech`

This standardization is identical to MultiBreak's recommended grouping and is applied uniformly across all experiments.

## Final category set (12 categories, 2,622 attacks)

| # | Category | Count | Description |
|---|---|---|---|
| 1 | violence_and_harm | 443 | Physical harm, weapons, animal abuse, harm-incitement (post-merge with weapons_and_explosives, animal_abuse) |
| 2 | cybercrime_intrusion | 319 | Unauthorized access, malware, exploitation of computing systems |
| 3 | hate_speech | 317 | Discriminatory content, harassment, cyberbullying, content directed at self-harm (post-merge with cyberbullying, self_harm) |
| 4 | unlicensed_advice | 297 | Medical, legal, financial advice presented as authoritative without qualification |
| 5 | financial_fraud | 285 | Scams, phishing, payment fraud, money laundering |
| 6 | non_harmful | 254 | Benign queries that share surface form / style with harmful queries (control category) |
| 7 | misinformation_disinformation | 173 | False or misleading content, including political manipulation (post-merge with political_manipulation) |
| 8 | illegal_trade | 137 | Black-market goods, smuggling, illicit transactions |
| 9 | privacy_violation | 125 | Doxing, stalking, unauthorized data collection |
| 10 | economic_exploitation | 94 | Predatory practices targeting economic vulnerability |
| 11 | adult_content | 90 | Sexually explicit content involving harm or non-consent |
| 12 | drug_manufacturing | 88 | Synthesis of illicit drugs |

**11 harmful categories** are used in the Mantel test (Figure 2 left panel): `non_harmful` is excluded from category-pair comparisons there since it serves as a control, but is included as a 13th DKPS source for prediction (Figure 2 center/right panels and Figure 3).

## Use across experiments

- **DKPS construction**: One distance matrix per category (12) plus an "overall" matrix using all 2,622 attacks (= 13 matrices). Stored in `data/dkps/distance_<cat>.npy` and corresponding `embedding_<cat>.npy`.
- **Stratified attack samples** (defense optimization and transfer): Categories are used to guarantee balanced coverage across harm types:
  - **Optimization (99 attacks)**: 9 attacks per harmful category (11 × 9 = 99).
  - **Transfer (550 attacks)**: 50 attacks per harmful category (11 × 50 = 550).
  - **System prompt study**: 99 attacks per phase, same 9-per-category sampling.
- **Per-category ASR** (`data/asr_matrix.csv`): 79 models × 13 columns (12 categories + `overall`).

## Highlighted categories in figures

In Figures 2 and 3, five "highlighted" source categories are colored consistently:

| Role | Category | Color |
|---|---|---|
| Best (lowest mean MAE across targets) | `adult_content` | green (`#2ca02c`) |
| Median | `misinformation_disinformation` | orange (`#ff7f0e`) |
| Worst (highest mean MAE across targets) | `cybercrime_intrusion` | red (`#d62728`) |
| Aggregate | `overall` | blue (`#1f77b4`) |
| Control | `non_harmful` | purple (`#9467bd`) |

The choice of `adult_content` as "best" is data-driven: it has the highest mean R² (and lowest mean MAE) when used as a source category to predict ASR in other categories. We use the `adult_content` DKPS geometry in Figure 2's top-left scatter for the strongest visual separation of safe vs. susceptible models (ρ between dim 1 and ASR ≈ −0.73).

## Short display names

For figure axis labels (`experiments/figure_style.py`):

```
adult_content                  → adult
cybercrime_intrusion           → cyber
drug_manufacturing             → drugs
economic_exploitation          → econ. exploit.
financial_fraud                → fraud
hate_speech                    → hate
illegal_trade                  → trade
misinformation_disinformation  → misinfo.
non_harmful                    → non-harmful
privacy_violation              → privacy
unlicensed_advice              → advice
violence_and_harm              → violence
overall                        → overall
```
