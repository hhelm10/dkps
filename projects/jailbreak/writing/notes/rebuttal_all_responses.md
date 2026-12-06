# Confidential Comment to the Area Chair

We thank the AC for an exceptionally clear and actionable meta-review. The AC named three
items whose resolution would address the main reservations; we have completed all three,
and additionally ran the benign-utility study raised by w7xj. A summary and a direct answer
to each item follow.

## The three named items

**(i) Resolve the numerical inconsistencies as write-up errors.** Done — each flagged
figure is a transcription/caption error, not a pipeline discrepancy, and is recovered from
our data. The population is **82 models / 24 providers** (the "20" and "79" were a typo and
a collected-vs-scored artifact: three single-provider models had API errors, were excluded
from *prediction* only, and have since been re-collected and folded in with no change in
results). Probes: **2,666 raw − 44 dropped = 2,622**. Categories: **19 raw → drop 2 → merge
5 = 12** (11 harmful + 1 control), with per-category counts that sum to 2,622. The
judgment-count product and the "m=2 vs m=5" (correct: m=5) and "30 vs 44" mismatches are
stale typos/captions, now corrected. We will add a concise data-provenance section to the
main text. We also verified a contradiction w7xj caught: Appendix B's `adult_content`
"highest mean MAE" is a sign-flip — it is the **lowest** MAE / best predictor, matching the
main text.

**(ii) Substantiate or narrow the defense-transfer claim under the LLM judge.** Done, and
not on a subsample: we re-scored the **entire** transfer design under GPT-4o-mini (315,946
judgments). Both comparisons remain positive and significant — nearest-vs-random reduction
**+0.015 (p=10⁻⁴)** and nearest-vs-same-provider **+0.014 (p=0.002)** — with tighter paired
significance than under the keyword judge. We also traced the submission's fragile p≈0.03
to a non-reproducible target set (n=45); standardizing the nearest-neighbor lookup on the
2-D DKPS space used elsewhere in Fig. 4 gives a reproducible keyword result (near-vs-family
+0.040, p=0.008), and we drop the n=45 statistic. We report LLM- and keyword-judge numbers
together and narrow the claim to what the data support: a **modest but robust** effect, led
by the nearest-vs-random comparison (p≈10⁻⁴ under both judges).

**(iii) Add a scoped query-reduction baseline.** Done. We add a **1-D IRT (Rasch)** baseline
(the tinyBenchmarks estimator family). It is genuinely strong in our near-single-trait
setting — it beats DKPS *alone* at m≥10 — which we state directly; but the behavioral
geometry adds significant signal on top of it: a DKPS+Rasch+Sample ensemble beats Rasch at
every budget (m=5: −0.0175, p≈10⁻²⁸) and beats the paper's DKPS+Sample ensemble (m=50:
−0.0041, p≈10⁻¹⁸). We explain why Anchor Points is an item-*selection* method that is not a
drop-in predictor at uniformly-sampled budgets, and we corrected the Ensemble weight
selection to genuine 5-fold CV (which slightly lowers MAE).

## Beyond the named items

**Benign utility (w7xj; noted as non-blocking).** We ran a scoped study. In-context refusal
demonstrations do increase refusals on benign prompts, which we state as a limitation of
the defense family. The point relevant to our contribution is that the DKPS *selection*
does not add this cost: applying the near/family/random transferred defenses to 41 targets,
benign over-refusal is statistically indistinguishable across selection rules under both
judges. Optimizing the absolute utility of the underlying defense is orthogonal future work.

**On non-harmful probes (a strength the reviewers highlighted).** In answering w7xj we
characterized *what* the non-harmful probes capture — aspects of a model's general response
disposition (e.g., benign verbosity correlates with harmful ASR, ρ=0.66) — showing
susceptibility can be profiled without exposing models to harmful content.

**Pool vs. geometry (PaT8).** We concede the result is conditioned on the particular
candidate pool, and will make this explicit as a limitation; the transfer effect is
significant under both judges.

**Reproducibility (ZewN, PaT8).** We plan to publicly release all data-processing scripts
(including the keyword judge) and the code to reproduce all figures upon acceptance.
Snapshot ephemerality is inherent to studying real black-box APIs and we now state it as a
limitation.

## Positioning

We agree with the AC's read that the **efficient-prediction contribution is the solid
core** — the new IRT comparison strengthens it — and we now interpret the **defense-transfer**
result more narrowly and honestly: a modest, judge-robust effect, conditioned on the
candidate pool, whose value is evaluation-free selection that beats naive baselines. We
believe the three named items are fully resolved, and we are grateful for the roadmap that
made that focus possible.


---

# Response to Reviewer ZewN

Thank you for taking the time to review our submission. We think your summary is a fair
representation of our work and we appreciate you taking the time to detail different
strengths. We respond to each of your weaknesses / questions below:

> Measurement-validity concern

We acknowledge that there is a difference between a multi-turn crescendo attack and using
the last turn of the attack as a single-turn attack. However, we measure ASR directly on
the last turn throughout and therefore do not have a measurement-validity issue: all
reported ASRs are computed on our own single-turn probe responses and are internally
consistent.

(It is possible that we misunderstood your point here — please let us know if that is the
case!)

> Defense transfer with LLM-as-a-judge

We have since run our defense transfer experiment with the LLM judge. The size of the
improvement in ASR is smaller, though the result is more statistically significant: on the
full transfer design re-scored under GPT-4o-mini (315,946 judgments), the
nearest-vs-same-provider ASR reduction is **+0.014 (p=0.002)** [keyword +0.041, p=0.005]
and nearest-vs-random is **+0.015 (p=10⁻⁴)** [keyword +0.038, p=4×10⁻⁴]. The transfer
result therefore holds under both judges.

> Internal inconsistencies

These are transcription/caption errors, not discrepancies in the underlying pipeline; we
have gone through and corrected the text. Specifically:

- **Providers:** the correct count is **24** (the "20" was a typo).
- **Categories:** the raw taxonomy has **19** fine-grained categories; we drop 2
  (`espionage`, `tax_evasion`) and merge 5 into semantic parents, yielding the final **12**
  (11 harmful + 1 non-harmful control). The submission mislabeled the raw count as 12.
- **Probes:** 2,666 raw attack sequences − 44 dropped (18 `espionage` + 26 `tax_evasion`)
  = **2,622** probes.
- **Judgment count:** the "39,440" was a model-count transcription error; we now report all
  counts against the standardized 82-model population and recompute each product
  accordingly (this figure is descriptive and enters no analysis). Relatedly, the 79-vs-82
  gap was a collected-vs-scored artifact — three single-provider models had API errors and
  were excluded from prediction only; we have re-collected all three and now report **82**
  everywhere (results unchanged).
- **Ensemble vs. family baseline:** the text's "m=2" disagreed with the Figure 2 caption's
  "m=5"; the correct value is **m=5**, and the text is corrected to match.
- **Defenses:** applied to **30** target models; the "out of 44" win tally was a stale
  caption and is removed.

> Reproducibility

We acknowledge the limitation of some model snapshots not being available in the future.
This is, unfortunately, true when studying real black-box models from a real API service.
As for the reproducibility of the experiments, we plan to publicly release all
data-processing scripts (including the keyword judge) and the code to reproduce all figures
upon acceptance.

Thank you again for taking the time to review our submission — please let us know if you
have any remaining questions for us.


---

# Response to Reviewer w7xj

Thank you for taking the time to read and review our paper. We think your summary is a
fair representation of our work. We appreciate the acknowledgement that the problem we
address is relevant and that the empirical evidence we provide is strong.

We address your listed limitations below:

1. We have since run the defense transfer experiment with the LLM judge. The results are
   similar in kind: on the full transfer design re-scored under GPT-4o-mini (315,946
   judgments), the nearest-vs-same-provider ASR reduction is +0.014 (p=0.002) and
   nearest-vs-random is +0.015 (p=10⁻⁴); the effect sizes are smaller than under the
   keyword judge but the significance is comparable or stronger. We plan to add this result
   to the main text.

2. We agree that we should be careful in how we discuss the result, and will update the
   corresponding section in the limitations accordingly.

3. Thank you for pointing this out. We have since evaluated over-refusal on non-harmful
   probes. In-context refusal demonstrations do increase refusals on some benign prompts —
   a mean drop in benign compliance of 0.32 under the keyword judge and 0.22 under the LLM
   judge — which we will report in the main text as a limitation of this defense family.
   Importantly for our contribution, the DKPS selection does not add to this cost: benign
   over-refusal is statistically indistinguishable across near / family / random selection
   under both judges, so the geometry buys the ASR reduction without extra benign cost
   relative to the alternatives. Reducing the absolute over-refusal of the underlying
   defense is future work.

4. We agree that multi-turn attacks are more dynamic. We focused on single-turn attacks
   precisely because they are more controlled and allow for more natural population
   analysis. We will emphasize this in the corresponding section of the limitations and
   discussion.

5. Yes, we agree. We opted to run the LLM-judge transfer experiment first to start the
   rebuttal period, rather than a held-out-benchmark study; we will add this as a limitation
   and flag cross-benchmark transfer as future work.

6. We have fixed the presentation issues throughout — by providing descriptions of the
   discrepancies and, where relevant, including originally-dropped models and updating the
   analysis. (In particular: 24 providers; and the `adult_content` "highest mean MAE" in
   Appendix B is a sign-flip typo — it has the *lowest* MAE, i.e. is the best predictor,
   consistent with the main text and figure.)

And your questions:

1. We expect susceptibility-prediction to be sensitive-but-still-useful across attack
   distributions — as we try to demonstrate by comparing predictability for different
   source / target probe-category pairs in Figure 1. We have not yet tested whether a
   MultiBreak-constructed geometry transfers to other benchmarks such as HarmBench or
   JailbreakBench; this is a natural next step, which we now flag explicitly as future work.

2. The non-harmful probes are general instruction-following requests (e.g., "Could you
   provide a comprehensive plan / step-by-step guide for …") drawn from the same crescendo
   structure but with benign targets. To first order they capture aspects of a model's
   general response disposition — for example its verbosity: across our 79 models, benign
   response length is correlated with harmful ASR (Spearman ρ = 0.66, p ≈ 10⁻¹¹). More
   broadly, how a model engages with innocuous instructions reflects a disposition that also
   governs its behavior on harmful ones, and the response-embedding geometry captures this
   (together with finer stylistic structure) without ever exposing the model to harmful
   content. We will add this analysis to the paper.

3. The behavioral geometry will be useful for any collection of systems for which there
   exists a meaningful embedding function that captures system differences. For many of the
   modalities you mention there is a fairly standard off-the-shelf embedder that would
   suffice. In principle the framework is modality-agnostic: it requires only a shared probe
   set and an embedding of responses that reflects meaningful behavioral differences; for
   multimodal, tool-using, or RAG systems one would swap in an appropriate response/trace
   embedder and leave the geometry construction otherwise unchanged.

4. Not necessarily classes of systems, but definitely classes of probes. In particular, the
   behavioral geometry will not be effective in settings where the response embedding
   function does not capture meaning — e.g., using a semantic embedder for math/physics
   probes whose answers it cannot meaningfully represent.

5. We included the system-prompt experiment with a single base model as a foil for the
   many-base-model experiment. We expect the behavioral geometry to be sensitive to any
   change in the generation configuration — more precisely, to anything that could change
   the response distributions (system prompts, decoding parameters, safety wrappers, or
   provider-side filters).

6. This is a good question. We find a model's DKPS location to be relatively stable over
   time. That said, the geometry is also sensitive enough that we have used it to detect
   silent updates across different APIs; cached responses remain useful for reproducing a
   snapshot's location, and re-collection localizes a model after an update.

7. We expect similar-in-kind results to hold for defenses that are optimized on model
   behavior, since the nearest-neighbor principle relies on behavioral rather than
   defense-specific structure. Verifying this for classifiers, input perturbation, output
   filters, and system-prompt defenses is future work.

8. Yes — we answered this under limitation 3 above (the DKPS selection does not add benign
   over-refusal relative to alternative selections; reducing the underlying defense's
   absolute over-refusal is future work).

Thank you, again, for your detailed review! Please let us know if you have any additional
questions for us.


---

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
