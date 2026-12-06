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
