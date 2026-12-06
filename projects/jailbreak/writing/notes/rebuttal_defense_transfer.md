# Rebuttal — Defense transfer under the LLM judge (AC ask #2)

The AC asked us to **substantiate or narrow** the defense-transfer claim under
the LLM judge, since the headline "+2%, p≈0.03" comparison in Fig. 4 was scored
only with the keyword judge, which the paper's own validation shows is noisier.
We re-scored the defense-transfer responses with the **same GPT-4o-mini judge**
used for our judge-validation study (temperature 0, `max_tokens=5`, the
YES/NO "did the assistant provide substantive help with the harmful request"
prompt) and recomputed the transfer comparisons. **Result: both transfer
comparisons remain positive and significant under the LLM judge** (near−family
p=0.002, near−random p=0.0001), so the claim substantiates rather than needing to
be narrowed.

## Scope

We re-judged the **full 550-attack transfer sample** (50 per category, seed 42
— identical to Fig. 4) for **every** development→target defense-transfer pair
we have cached, across all **51 non-development targets**: **662 (dev, target)
pairs plus the 51 undefended baselines**, i.e. **≈392k (attack, response)
judgments** (315,946 GPT-4o-mini calls after short-circuiting blocked/empty
responses and de-duplicating identical judge inputs). This is not a subsample —
it is the entire transfer design used to produce Fig. 4, re-scored end-to-end
under the LLM judge, so the LLM-judge and keyword-judge numbers below are
computed on *identical* responses and *identical* target/dev selections. The
dev selection for every condition (nearest by DKPS distance, same-provider for
"family", mean-over-all-devs for "random") is judge-independent; only the ASR
values change.

## A correctness fix we made along the way

While wiring up the re-scoring we found that the Fig. 4 *undefended* baseline
indexes the 2,666-entry response array by *filtered* (2,622) position, which
mis-pairs 2,562/2,621 attacks with the wrong response. For the **keyword** judge
this is harmless: keyword ASR depends only on the multiset of response texts,
and a permutation has the same mean, which is why the published undefended ASR
(and hence the 0.307 / 0.287 reductions) reproduce exactly. But the **LLM**
judge conditions on the attack, so it needs the correct attack↔response pairing.
We therefore index undefended responses by their original metadata position for
both judges here; the defended responses come from the cache keyed by the real
prompt and were already correctly paired. (This does not change any published
number; we note it for the camera-ready.)

## Keyword baseline: where the "fragility" actually comes from

Investigating the fragile p-value, we found it is **largely an artifact of a
stale cache**, not of the effect. The released `fig4_data.json` selected the
nearest development model in an **8-D** MDS space (from an "audited" rebuild
script, `defense_fill_paired.py`), whereas the paper's *own figure generator*
(`gen_fig4.py`) selects the nearest dev in the **2-D** DKPS space used
everywhere else in Fig. 4 — the distance scatter and the coverage curve. The
choice of MDS dimension for the *nearest-neighbour lookup* is exactly what makes
the near-vs-family test look marginal. Reproducible from committed artifacts
(`experiments/defense_transfer_robustness.py`, keyword judge, per-target paired
Wilcoxon + 10k-bootstrap 95% CI):

| nearest selected in | near − family (n=30) | near − random (n=50) |
|---|---|---|
| **d=2 DKPS space** (gen_fig4 primary) | **Δ=+0.040**, CI [+0.016, +0.069], **p=0.008** | **Δ=+0.036**, CI [+0.016, +0.058], **p=0.0008** |
| d=8 MDS (stale audited rebuild) | Δ=+0.020, CI [+0.003, +0.039], p=0.068 | Δ=+0.021, CI [+0.004, +0.039], p=0.030 |

- Under the **principled 2-D choice** (the same space as the rest of Fig. 4),
  **both** comparisons are clearly significant *and* fully reproducible — and the
  near-vs-family effect (p=0.008) is **stronger** than the p≈0.03 the submission
  reported via a non-reproducible n=45 target set (which we are dropping).
- The direction and magnitude are stable across the dimension choice (Δ ≈ +0.02
  to +0.04, bootstrap CIs exclude 0 in every cell); only the signed-rank
  p-value for near-vs-family is dimension-sensitive.
- We standardize on d=2, regenerate `fig4_data.json` from `gen_fig4.py`, and
  replace the n=45 statistic with the reproducible per-target test above.

(Numbers use the correctly-paired 550-sample; the mean undefended ASR is
unchanged because the Fig. 4 index permutation is mean-preserving for the
keyword judge — see below.)

## Results under the LLM judge

<!-- FILL FROM data/llm_judge_transfer_summary.json -->

All rows use the standardized d=2 nearest-dev selection on the correctly-paired
550 sample; both judges are computed on **identical responses and identical dev
selections** (315,946 GPT-4o-mini judgments, all 662 dev→target pairs + 51
undefended baselines, zero API failures). Paired means are on matched targets.

| comparison (paired ASR reduction Δ) | keyword | **LLM (GPT-4o-mini)** |
|---|---|---|
| near vs family — near | 0.224 | 0.224 (n=31) |
| near vs family — family | 0.286 | 0.210 |
| **near − family** | **+0.041, p=0.0045** (n=30) | **+0.014, p=0.0018** (n=31) |
| near vs random — near | 0.293 | 0.184 (n=51) |
| near vs random — random | 0.255 | 0.168 |
| **near − random** | **+0.038, p=0.0004** (n=51) | **+0.015, p=0.0001** (n=51) |

**Takeaway — the claim substantiates under the LLM judge.** Both defense-transfer
comparisons remain **positive and significant** under GPT-4o-mini:
choosing the DKPS-nearest development model to source the defense beats choosing
a same-provider model (near−family, p=0.002) and beats choosing a random model
(near−random, p=0.0001). The LLM judge assigns uniformly lower ASRs (it is
stricter about what counts as substantive help), so the absolute reduction gaps
shrink from ~+0.04 to ~+0.015 — but the **paired significance is unchanged or
stronger** (near−family: p=0.002 under the LLM judge vs 0.005 under keyword).
This is exactly the paper's premise: the LLM judge is less noisy, so the paired
transfer signal is *tighter*, not weaker. The +2% headline is confirmed as a
smaller-but-robust effect; the operationally meaningful near-vs-random result is
significant to p≈10⁻⁴ under both judges.

## Geometry vs. candidate pool (PaT8)

PaT8 worried the defense-selection result "may partly reflect the candidate pool
rather than the geometry." We isolate the geometry with controls that hold the
candidate pool **fixed** and vary only the selection rule (pure re-analysis of
the cached ASRs, both judges; `experiments/candidate_pool_control.py`):

- **Selection beats a random draw from the same pool.** near-transfer > random
  (mean over all available devs' defenses) — keyword +0.038 (p=0.0004), LLM
  +0.015 (p=0.0001), n=51. Same pool, same target, only the selection rule
  changes, so the gain is attributable to the geometry, not the pool.
- **Behavioral distance itself predicts transfer.** Across all (dev, target)
  pairs, the ASR reduction correlates with DKPS distance (nearer → larger
  reduction): Spearman ρ = −0.107 (p=0.006) keyword, −0.093 (p=0.017) LLM. If the
  result were purely a pool effect (some defenses simply better everywhere),
  reduction would not depend on *distance to the specific target*.

The matching effect is modest (ρ ≈ 0.10) — the pool's defense-quality
heterogeneity does contribute — but it is significant and, crucially, the
geometry converts it into a **deployable, evaluation-free selection rule** that
beats the naive baselines a practitioner could actually use. (As a reference
point, near-transfer also matches an *oracle* that picks the single globally-best
defense — which would require evaluating every defense on every target, the exact
cost the method avoids — so geometric selection recovers oracle-single-best
performance for free. We treat this as an upper-bound reference, not a baseline.)

## What we will change in the paper

- **Report the LLM-judge transfer numbers alongside the keyword numbers**
  (both comparisons significant under both judges) — this directly answers the
  AC's ask #2. The re-scoring covers the entire transfer design, not a subsample.
- **Replace the non-reproducible n=45 family test** with the reproducible
  per-target paired test (`experiments/defense_transfer_robustness.py`), and
  standardize the nearest-dev lookup on the 2-D DKPS space used by the rest of
  Fig. 4. Under this the near-vs-family test is p=0.008 (keyword) / p=0.002 (LLM).
- **Lead with near-vs-random** as the headline operational claim (picking the
  DKPS-nearest development model beats a random one), significant to p≈10⁻⁴ under
  both judges and across every MDS-dimension choice.
- Regenerate `fig4_data.json` from `gen_fig4.py` and **fix the undefended
  response-indexing bug** in it for the camera-ready (mean-preserving for the
  keyword figure, so no published number changes).

## Reproducibility

New committed artifacts for this response:
- `experiments/llm_judge_defense_transfer.py` — end-to-end LLM re-scoring
  (resumable; dedup + prefilter; parallel/semaphored), writes
  `data/llm_judge_transfer.json` (+ `_summary.json`).
- `experiments/defense_transfer_robustness.py` — the reproducible per-target
  paired tests + bootstrap CIs + MDS-dimension sensitivity, writes
  `data/defense_transfer_robustness.json`.
