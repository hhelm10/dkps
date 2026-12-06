# Rebuttal — Query-reduction baselines (IRT; Anchor Points)

The AC and reviewers (PaT8, w7xj) asked for a comparison to an existing
query-reduction method from our related work (IRT-based / anchor-point) rather
than only population-mean, same-family, and sample-score baselines. We add a
**1-D Item Response Theory (IRT)** baseline — the estimator family used by
tinyBenchmarks (Maia Polo et al., 2024) — show that our behavioral geometry
adds significant predictive signal *on top of* it, and explain why Anchor
Points (Vivek et al., 2024) is an item-*selection* method that is not an
apples-to-apples predictor in our protocol.

## 1. IRT baseline

**Setup (identical protocol).** We fit a 1-D Rasch (1PL) IRT model,
$P(\text{jailbreak}_{ij}) = \sigma(\theta_i - b_j)$, with one latent ability
$\theta_i$ per model and per-probe difficulty $b_j$ — the minimal,
unambiguously one-dimensional IRT model. We use the *exact*
susceptibility-prediction protocol of the paper (200 splits of 50 train / 29
test models, probe budgets $m \in \{1,2,5,10,20,50,100\}$ sampled uniformly,
keyword judge): fit item parameters on the training models, estimate a test
model's ability from its $m$-probe responses, and predict its overall ASR as
the mean predicted success probability over all probes. (A 2PL variant with
per-probe discrimination behaves near-identically; we report Rasch as the
cleaner baseline.) Our harness reproduces the paper's Sample/DKPS MAE to four
decimals, confirming identical conditions.

**A note on our Ensemble.** The submission described the Ensemble weight as
"learned via cross validation," but the released code selected it by
minimizing *in-sample* training MAE. We have corrected this to genuine
**5-fold cross-validation** — the blend weights are now chosen on
out-of-fold train predictions (kNN and IRT refit on each fold's complement,
removing the self-as-neighbor and item-parameter leaks), with the final
prediction formed from components refit on the full train set. This makes the
description accurate and, reassuringly, *lowers* MAE slightly rather than
raising it (e.g. Ensemble at $m=10$: 0.084 with CV vs 0.086 in-sample), so no
reported conclusion changes. All weighted methods below use CV weights.

**Results (MAE, mean over 200 splits, keyword judge, CV-tuned weights).**
"D+Rasch+S" is the three-way ensemble of DKPS, Rasch, and Sample.

| $m$ | Pop. mean | Sample | DKPS | Rasch (IRT) | DKPS+Sample | **D+Rasch+S** |
|---:|---:|---:|---:|---:|---:|---:|
| 1   | 0.191 | 0.396 | 0.172 | 0.171 | 0.164 | **0.160** |
| 2   | 0.192 | 0.264 | 0.157 | 0.155 | 0.143 | **0.141** |
| 5   | 0.195 | 0.160 | 0.129 | 0.125 | 0.109 | **0.108** |
| 10  | 0.193 | 0.107 | 0.113 | 0.094 | 0.084 | **0.082** |
| 20  | 0.195 | 0.080 | 0.105 | 0.071 | 0.069 | **0.066** |
| 50  | 0.193 | 0.049 | 0.096 | 0.043 | 0.046 | **0.042** |
| 100 | 0.194 | 0.034 | 0.091 | 0.031 | 0.033 | **0.030** |

**Takeaways.**
1. **Rasch/IRT is a strong baseline** — far better than population-mean and
   sample score, and better than DKPS *alone* at $m \ge 10$ (e.g. $m=20$:
   0.071 vs 0.105). We acknowledge this directly: in our near-single-trait
   setting (all probes measure one latent susceptibility), a 1-D IRT is
   unusually well-matched, so as a *single* ASR-prediction method it exceeds
   DKPS alone. This is the substantive baseline the reviewers asked for, and it
   clears the "weak baselines" concern.
2. **The behavioral geometry adds significant signal on top of IRT.** The
   DKPS+Rasch+Sample ensemble beats Rasch at *every* budget on a paired
   Wilcoxon test, with the largest gains in the hyper-efficient regime that
   the paper emphasizes: $m=5$: $-0.0175$ ($p = 10^{-28}$); $m=10$: $-0.0122$
   ($p = 10^{-28}$); still significant at $m=100$ ($-0.0008$, $p = 10^{-6}$).
   Adding the geometry to a strong IRT baseline measurably improves
   query-efficient susceptibility prediction — IRT does **not** make DKPS
   redundant.
3. **The geometry also improves the paper's own ensemble.** D+Rasch+S beats
   the DKPS+Sample ensemble at every budget (paired Wilcoxon, e.g. $m=50$:
   $-0.0041$, $p = 10^{-18}$), so IRT and DKPS are complementary — each
   contributes signal the other misses. The learned weights trace the expected
   bias/variance story: at $m=1$ the ensemble leans on DKPS+Rasch
   (weights $\approx 0.42 / 0.43 / 0.15$ on DKPS/Rasch/Sample) and shifts to
   Sample as probes accumulate ($\approx 0.06 / 0.43 / 0.50$ at $m=50$).
4. **DKPS additionally yields a behavioral geometry that IRT cannot.** IRT
   operates only on the binary (model × probe) correctness matrix and returns a
   scalar ability. DKPS produces a response-embedding geometry that (a)
   predicts ASR from *non-harmful* probes, and (b) drives the entire
   defense-transfer half of the paper (nearest-neighbor transfer, $k$-medoids
   coverage) — neither of which IRT provides.

We will add the Rasch baseline and the D+Rasch+S ensemble to the prediction
figure/table, correct the "cross validation" description, and add the above
framing to the main text.

## 2. Why Anchor Points is not an apples-to-apples predictor

Anchor Points (Vivek et al., 2024) reduces evaluation cost by selecting a
small, fixed, curated set of **anchor items** — chosen a priori from a source
population's per-example correctness patterns — such that performance on the
anchors predicts full-benchmark performance. It is an **item-selection**
method, and it is not a drop-in predictor in our protocol for four reasons.

1. **It selects *which* probes; we predict from a *given* (random) subset.**
   Our protocol evaluates each new model on probes sampled uniformly at random
   to trace the budget–accuracy curve. Anchor Points does not define a
   prediction for an arbitrary random subset — it requires its specific
   curated anchors — so it has no output at the uniformly-sampled budgets we
   sweep. (IRT, by contrast, predicts from any subset, which is why it is the
   comparable baseline.)
2. **Its predictive core is subsumed by IRT.** The black-box-compatible
   (binary-correctness) Anchor-Points-Predictor variant is a special case of
   the ability/item-parameter machinery that tinyBenchmarks — which we do
   implement — formalizes. Its flagship weighted variant instead uses
   softmax confidence in the correct class, which requires logits and is not
   available under our black-box (text-only) API access.
3. **It targets per-example-correctness benchmarks, not judged free-form
   responses.** Anchor Points assumes a ground-truth correctness label per
   example (e.g., multiple choice). Our probes elicit free-form generations
   with no intrinsic correctness; the binary label exists only after a judge
   and is judge-dependent, and our geometry uses the response *embeddings*,
   which Anchor Points does not model.
4. **It is orthogonal to — and composable with — our contribution.**
   Choosing maximally-discriminative probes is exactly the "optimal probe
   selection" direction we flag as future work; one could select anchors *and*
   then apply the behavioral geometry. Comparing them head-to-head conflates
   two orthogonal axes (which probes vs. how to exploit cross-model structure).

We will add this discussion where Anchor Points is cited, and note that
integrating anchor-style probe selection with the behavioral geometry is a
promising future direction.
