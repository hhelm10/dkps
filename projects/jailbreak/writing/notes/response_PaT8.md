# Response to Reviewer PaT8

Thank you for taking the time to review our submission and your constructive critique.
We think that your summary is a fair representation of our work and appreciate your noted
strengths. We address each weakness and question below.

> There are self-conflicting contents… "82 models across 24 providers" … "79 143 models spanning 20 providers"

The 79-vs-82 gap is the difference between the number of models we originally scoped and
the number of models that we were able to get valid responses from. We have since been
able to get valid responses from the three missing models and have updated the text and
results to reflect this; the results are unchanged in substance. The correct provider
count is **24** (the "20 providers" was a typo), and we now report 82 models / 24
providers throughout.

We will also update the description of our claims, such as describing when both processes
need to be repeated: any time the user expects the response distribution to a given query
to change, the model's ASR and nearest defense transfer should be re-estimated. We have
made similar changes throughout (and sharpen the "different model weights, system prompt,
fine-tune, context" wording, which conflated overlapping axes).

> The baseline methods for comparison … are very basic and weak … Comparison with existing SOTA …

We have added IRT — the standard baseline for query-efficient evaluation [Polo] — as a
baseline. Here is how the behavioral-geometry-based methods compare (MAE, keyword judge,
mean over 200 splits, CV-tuned ensemble weights):

| m (probes) | Sample | DKPS | Ensemble (DKPS+Sample) | Rasch (IRT) | **DKPS+Rasch+Sample** |
|---:|---:|---:|---:|---:|---:|
| 1   | 0.396 | 0.172 | 0.164 | 0.171 | **0.160** |
| 5   | 0.160 | 0.129 | 0.109 | 0.125 | **0.108** |
| 10  | 0.107 | 0.113 | 0.084 | 0.094 | **0.082** |
| 50  | 0.049 | 0.096 | 0.046 | 0.043 | **0.042** |
| 100 | 0.034 | 0.091 | 0.033 | 0.031 | **0.030** |

Here *Sample* is the empirical ASR on the m sampled probes; *DKPS* is kNN regression on
the DKPS coordinates induced from those m probes; *Ensemble (DKPS+Sample)* is the paper's
original convex ensemble; *Rasch (IRT)* is a 1-parameter IRT that predicts overall ASR
from the m-probe responses via the fitted latent ability; and *DKPS+Rasch+Sample* is a
convex ensemble of all three (weights chosen by 5-fold cross-validation). IRT is a strong
baseline in our near-single-trait setting — it beats DKPS alone at m≥10 and even edges the
paper's DKPS+Sample ensemble at large budgets (m=50: 0.043 vs 0.046) — but the behavioral
geometry adds significant signal on top of it: the DKPS+Rasch+Sample ensemble beats Rasch
at every budget (m=5: −0.0175, p≈10⁻²⁸) and beats the DKPS+Sample ensemble at every budget
(m=50: −0.0041, p≈10⁻¹⁸). IRT will be added to both efficiency figures, and we add a
description of IRT and how it complements our geometric approach to the main text (as well
as why Anchor Points is an item-*selection* method that is not a drop-in predictor at
uniformly-sampled budgets).

> The defense-transfer study only evaluates one defense family … reported only with the keyword judge … the defense-selection result may partly reflect the candidate pool rather than the geometry.

We have since added results for LLM-as-a-judge defense transfer. The results are similar
in kind to the keyword judge: re-scoring the full transfer design under GPT-4o-mini
(315,946 judgments), both comparisons remain positive and significant — nearest-vs-random
ASR reduction **+0.015 (p=10⁻⁴)** [keyword +0.038, p=4×10⁻⁴] and nearest-vs-same-provider
**+0.014 (p=0.002)** [keyword +0.041, p=0.004]. Absolute ASRs are lower under the LLM
judge, but the paired significance is comparable or stronger.

Regarding the candidate pool: yes, our result is conditioned on the particular candidate
pool, though it is significant under both the keyword judge and the LLM-as-a-judge. We
will make this conditioning more explicit and add it as a limitation.

> The dataset the authors used for evaluation is not available … running logs are not available.

We received the dataset from the authors after reaching out to them, so that we could use
their last turn as a single-turn attack. They told us they plan to release it all
publicly, though they did not give us a time frame; we have since reached out again and
have not yet heard back. On our side, we plan to publicly release all data-processing
scripts (including the keyword judge) and the code to reproduce all figures upon
acceptance.

**Questions.** Your two questions — evaluating defense transfer with an LLM judge, and
comparing to a SOTA query-reduction baseline — are answered by the defense-transfer and
baselines items above (yes to both: the LLM judge confirms the transfer result, and the
behavioral geometry improves on the IRT baseline at every budget).

---

We believe we have adequately addressed your mentioned weaknesses and questions — please
let us know if you have any remaining questions! Thanks again for your time.
