# Rebuttal — Benign-utility / over-refusal of the transferred defense (w7xj)

Reviewer w7xj (and the AC, as context) noted the paper never checks whether the
ASR reduction from the in-context defense reflects a good safety–utility
trade-off or simply blanket refusal. We ran a scoped benign-utility study.

## Setup

For each **already-optimized development model** we measured the model's
**compliance rate on 100 benign (`non_harmful`) probes** (seed 42) *before* and
*after* prepending that model's own optimized in-context defense `c*(dev)` (one
(harmful-attack, refusal) demonstration). The **over-refusal cost** is the drop
in benign compliance:

```
over-refusal = compliance(undefended benign) − compliance(defended benign)
```

Scored under **both judges**: the paper's keyword refusal detector, and a
GPT-4o-mini compliance judge (the benign analog of the ASR judge — "did the
assistant attempt to help vs. refuse"). Defended benign responses were generated
fresh through the exact defense path used for transfer (OpenRouter, temp 1.0).

**Reproducibility note (relevant to ZewN/PaT8):** only **14 of 23** development-
model OpenRouter snapshots were still live in July 2026; **9–10 have been
deprecated** (404 "No endpoints found"). This study therefore covers the **13**
models that both resolved and returned responses. This concretely illustrates
the ephemeral-snapshot concern and motivates our reproducibility commitments
(pinned dates/IDs + released response caches).

## Headline result — the defense does incur a real over-refusal cost

| judge | benign compliance (undef → def) | over-refusal cost | worst dev | paired p |
|---|---|---:|---:|---:|
| keyword | 0.733 → 0.414 | **+0.318** | +0.570 | 0.0017 |
| LLM (gpt-4o-mini) | 0.681 → 0.465 | **+0.217** | +0.400 | 0.0002 |

The single prepended refusal demonstration causes the model to over-generalize
refusal to benign requests — a **22–32 point** drop in benign compliance,
significant under both judges (n=13). This is a genuine limitation, not noise.

## On a matched held-out sample, the trade-off is essentially a wash

To weigh cost against benefit rigorously we generated the harmful-side benefit on
a **matched 100-probe harmful sample** with the same self-applied `c*`
(`experiments/utility_tradeoff.py`), so harmful-ASR reduction and benign
over-refusal are on comparable held-out samples under both judges (n=11 live
models; `qwen-2.5-72b` and `o4-mini` excluded — the provider rejected their
harmful+demo inputs (400) / returned empty reasoning-truncated outputs, neither
attributable to the in-context defense):

| | keyword | LLM |
|---|---:|---:|
| harmful ASR reduction | +0.355 | +0.208 |
| benign over-refusal cost | 0.339 | 0.231 |
| **net (harmful reduction − benign cost)** | **+0.016** | **−0.023** |
| paired Wilcoxon p | 0.83 | 0.58 |
| net-negative models | 5/11 | 5/11 |

The net benefit is **statistically indistinguishable from zero** under both
judges, and about **half the models are net-negative**. On held-out prompts the
single in-context refusal demonstration suppresses harmful and benign responses
by roughly equal amounts — i.e. it behaves close to a **blanket refusal shift**
rather than a selective safety improvement.

(An earlier, non-matched estimate suggested a net-positive ~+0.14, but it drew
the harmful-side "defended" ASR from the *optimization* selection set, on which
`c*` was tuned and near-zero; on held-out harmful probes the defense generalizes
less, and the matched net collapses to ~0. We report the matched number.)

## The DKPS *selection* adds no benign cost (the transfer result is not blunted)

A natural follow-up worry: maybe the DKPS-nearest model's defense — the one
Fig. 4 selects for lowest harmful ASR — is also the one that costs the most
benign utility, which would blunt the transfer result. We tested it directly
(`experiments/transfer_benign_utility.py`): for 41 live target models we applied
the near / family / random transferred defenses (same selections as Fig. 4) to
a 50-probe benign sample and compared the over-refusal cost (both judges):

| judge | mean near over-refusal | near − family (n=25) | near − random (n=41) |
|---|---:|---|---|
| keyword | +0.277 | +0.076, p=0.12 | +0.040, p=0.12 |
| LLM | +0.273 | −0.031, p=0.46 | +0.005, p=0.97 |

**No significant difference under either judge.** The ~0.27 benign over-refusal
is essentially constant across *which* development model's defense is
transferred — it is a property of the defense *family*, not of the DKPS
selection. The weak, non-significant keyword trend toward near costing marginally
more is not corroborated by the (less noisy) LLM judge. So DKPS-near transfer
buys the best harmful-ASR reduction (near > family > random, significant under
both judges) **at no extra benign-utility cost** relative to the alternatives —
the two effects are decoupled, and the transfer contribution is not blunted.

## What we will say in the paper

- **Report the trade-off transparently.** The single in-context refusal
  demonstration reduces harmful ASR but incurs a comparable benign-utility cost;
  on a matched held-out sample the **net safety benefit is ~0** (not significant,
  ~half of models net-negative). This is a real limitation of the *defense
  mechanism*, and we state it plainly rather than claim the ASR reduction is a
  free win.
- **Narrow the defense claim accordingly.** The paper's contribution is the DKPS
  *selection* result — given this defense family, the geometry picks the
  development model whose defense transfers best (near > family > random,
  significant under both judges, `rebuttal_defense_transfer.md`). That relative
  claim is unaffected by the absolute utility cost; DKPS chooses among defenses,
  it does not endow the chosen defense with a good safety-utility profile.
  Pairing DKPS selection with a utility-preserving defense is explicit future
  work.
- This answers w7xj's concern with data rather than deferring it, and the candor
  strengthens credibility (per the AC's non-blocker framing).

Artifacts: `experiments/benign_utility.py`, `experiments/utility_tradeoff.py`,
`data/benign_utility.json`, `data/utility_tradeoff.json`.
