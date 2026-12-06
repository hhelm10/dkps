# Camera-ready plan (NeurIPS 2026, Accept – poster)

Decision 2026-09-24. AC asks: incorporate the new experiments and corrected
descriptions; keep defense-transfer scoped (single defense family,
within-distribution, over-refusal comparable-not-better); cross-benchmark and
multi-turn stay as disclosed future work.

Source of truth for the manuscript: the latest source pasted 2026-10-29 (not
`paper/main.tex`, which is an older pilot-era draft).

---

## 0. Blocker: the 79 → 82 claim is not backed by the repo

The rebuttal (AC, ZewN, PaT8 responses; `rebuttal_consistency.md` §1a) says we
**re-collected the 3 errored models and re-ran prediction on all 82, results
unchanged**. The repo says otherwise:

| Artifact | Models | Missing |
|---|---|---|
| `data/responses/` (nomic DKPS input) | 82 | none, but ernie/inflection/reka still have 468/556/418 error-or-empty responses (files dated 2026-04-03) |
| `data/scores_matrix.npy` (prediction, IRT) | 79 | ernie, inflection, reka |
| `data/robustness/llm_judge_results.json` (493-intent LLM judge) | 80 keys* | ernie, inflection, reka |
| `data/embeddings_robustness/` (4 extra embedders) | 80 each* | ernie, inflection, reka |

\*80 = 79 + one extra key; check what it is (it also explains 39,440 = 493 × 80).

ernie-4.5 and inflection-3 were already 404 on OpenRouter in July 2026, so
re-collecting them through the same API is likely impossible. Decide:

- **A. Re-collect what's possible.** Retry only the errored prompts: reka via
  OpenRouter if live; ernie-4.5-21b-a3b is open-weights, so we could run it
  locally or through another host. Inflection likely can't be recovered.
  Mixed-source snapshots need a disclosure.
- **B. Report it honestly (recommended unless A fully works).** 82 collected;
  79 with complete responses used for prediction; geometry, clustering and
  transfer use all 82 (as they already do). Describe this clearly in the
  provenance section. The rebuttal's "re-collected, results unchanged" sentence
  is then not delivered; the camera-ready text has to be accurate even though
  it walks that back.

Everything below that says "82" for the prediction pipeline depends on this
decision.

---

**Decision 2026-10-29: option B (stay with 79 for prediction).** Text must
describe 82 collected / 79 with complete responses used for prediction; geometry,
clustering, transfer use 82.

## 0b. Transfer: what actually changed vs the submission

`experiments/transfer_dim_sweep.py` (offline, both judges, 51 targets):

- The index bug is mean-preserving for the keyword judge, so it does not change
  any effect size. The only thing that moved the numbers is the space used for
  the nearest-dev lookup (submission center panel: d=8; left/right panels: d=2).
- Near vs random: significant at every d (1, 2, 3, 4, 8, 16, full D) under both judges.
- Near vs family: kw +0.041 (p=0.005) and llm +0.015 (p=0.002) at d=2, but only
  +0.020 / +0.007 (p≈0.07 / 0.10) at d=8. d=2 is the peak. Full D (no MDS):
  kw +0.026 (p=0.03), llm +0.009 (p=0.04).
- Use one content-filter rule for both judges (keyword-based), so both judges
  share identical dev sets (n_family = 30 for both).
- Choosing d from data (2026-10-29):
  - Outcome-free scree elbow (Zhu–Ghodsi) on the DKPS distance matrix: d=2.
  - Nested leave-one-target-out CV (`experiments/transfer_dim_cv.py` →
    `data/transfer_dim_cv.json`): kw picks d=2 in 51/51 folds; LLM picks full D
    in 50/51 (margin 0.1843 vs 0.1835). Held-out: kw near−random +0.038
    (p=4e-4), near−family +0.041 (p=0.005); LLM near−random +0.014 (p=1e-4),
    near−family +0.009 (p=0.036).
  - Disjoint tuning set (23 dev models as targets, kw only): picks d=8 (0.236
    vs 0.223 at d=2). Small n, and dev models (mostly medoids) are not a
    random sample of targets.
  - Takeaway: the space differences are within noise; near > random holds
    everywhere. **Primary = nested CV (user, 2026-10-29)**; elbow + sweep +
    disjoint-set result go in the appendix.

## 0c. Fig 4 rebuild status (`experiments/fig4_compute.py` → `data/fig4_data_cr.json`)

- Center-panel numbers done for both judges (nested-CV space).
- Submission's left panel ρ=−0.68 (p=0.03) was computed in **d=8**. Distance
  dependence by space (binned decile ρ, p): kw d=2 −0.44 (0.20), d=8 −0.75
  (0.013), full −0.88 (0.001); LLM d=2 −0.66 (0.04), d=8 −0.81 (0.005),
  full −0.82 (0.004). **Decided 2026-11-01: full distance matrix** (the δ the
  paper defines; no dimension choice). Report per-space values in appendix.
- xfer(size): **dropped (2026-11-01)** — generating code never committed,
  proprietary sizes undocumented.
- Random-example baseline: **being LLM-judged (2026-11-01)** via
  `experiments/llm_judge_random_baseline.py` → `data/llm_judge_random_baseline.json`
  (110k calls). Convention: per-example ASR = mean over collected responses (as
  the stored keyword baseline); 5 examples on the 550 sample. Reproduces the
  stored keyword values exactly except reka-flash-3 (stored kept 1 of 5 examples).
  Note: transfer pairs count a missing response as refusal (pairs with >55
  missing dropped) — a different missing-data rule; mention in the appendix.
- Plot script: `experiments/gen_fig4_cr.py` (2 rows: keyword / LLM).
- 2026-11-01: random-example LLM judging done (110,338 calls, 0 failures).
  Center panel now uses the 30 targets with a same-provider dev for all bars
  (paired). Order random-example < random-dev < family < near under both judges.
  Under LLM, random-dev beats random-example slightly (+0.008, p=0.02 on 30;
  +0.006, p=0.03 on 51) — the "indistinguishable" claim holds for kw only.
- Coverage curve had the same mismatched-target bug (also in the submission's
  gen_fig4.py): each point averaged over the targets the selected devs happened
  to cover (K=1 medoid 27 targets, K=3 44, random devs ~29). **Fixed 2026-11-01**:
  coverage computed on the 15 targets that have every medoid and every random
  dev. Medoid sets beat random sets at K=2–5 under BOTH judges (paired Wilcoxon
  vs mean over all random K-subsets: kw p=0.009/0.006/0.001/0.009, LLM
  p<0.001/0.001/0.036/0.013; medoids win 11–13/15). LLM peaks K=3–5, then
  random catches up (K≥6). kw rises to K≈4 then slowly. Caveat: n=15.
  Text: "a handful (3–5) medoids capture most of the benefit"; K=1 medoid is
  below the random-example line under kw.
- k-medoids code is PAM (sum objective): fix the "minimize the maximum
  distance" text.

## 1. Code fixes and recomputation (no new API calls)

Fig 3 rebuild: `experiments/fig3_compute.py [kw|llm]` → `data/fig3_data_cr_{kw,llm}.json`
(CV α, Rasch, DKPS+Rasch+Sample, pop mean, family; MAE + PR from the same splits).

- [ ] `gen_fig3.py:112`: tune α with 5-fold out-of-fold CV (port from
      `irt_baseline.py`). Text claims CV; code uses in-sample error.
      Affects: Fig 3, α=11%/73%, AUPRC 0.87/0.94/0.84, "m=2 vs m=5",
      **and the robustness table** (Ensemble rows use the same α).
- [ ] Add Rasch and DKPS+Rasch+Sample curves to Fig 3 (both judges if
      the LLM-judge IRT run exists; otherwise run it — cheap, offline).
- [x] Rerun robustness table (5 embedders × 5 d) with the CV α —
      `experiments/robustness_table_cr.py` → `data/robustness_table_cr.json`
      (in-sample α reproduces the submitted table to 1e-5). DKPS rows unchanged;
      Ensemble gains rise slightly: m=5 +0.045…+0.054, m=10 +0.018…+0.024,
      m=50 +0.002…+0.003.
- [x] Fig 3 rebuilt (`fig3_compute.py`, `gen_fig3_cr.py`); kw matches rebuttal
      IRT table to 6e-5. α now 17% (m=1) / 84% (m=50). Ensemble ≥ family from
      m=1 (kw) / m=5 (LLM). Robustness-section LLM AUPRC sentence is wrong in
      the submission (see chat 2026-11-01); rewrite.
- [ ] `gen_fig4.py`: fix the undefended indexing bug; nearest-dev lookup in
      d=2 (already); regenerate `fig4_data.json` (current file is the stale
      d=8 build).
- [ ] Recompute all Fig 4 numbers from the regenerated data, both judges:
      left-panel ρ (−0.68, p=0.03, 10 bins), center-panel p-values
      (0.13 / 0.42), DKPS 0.307, win tally ("18 vs 15 out of 44" → out of the
      real n), median/mean win sizes (7.5%/11.1%, 1.4%/3.4%),
      candidate-distribution figure, top-20% claim, coverage curve,
      `economic_exploitation_14` ≈40%.
- [ ] Add xfer(size) under the LLM judge (summary JSON has only
      near/family/random).
- [ ] Reconcile n_family: 30 (kw) vs 31 (llm) in `llm_judge_transfer_summary.json`.
- [ ] Over-refusal table from `benign_utility.json`,
      `transfer_benign_utility.json`, `reopt_*`/OR battery.
- [ ] Non-harmful verbosity ρ=0.66 (currently on 79).
- [ ] Judge agreement table (r=0.864, ρ=0.866) — recompute if population changes.
- [ ] System-prompt study: verify "+0.011, p=0.002" vs Fig 6 values
      (memory says near 0.349 vs rand 0.332 = +0.017).
- [ ] `numbers_of_record.json`: one script dumps every number quoted in the
      paper; all text edits copy from it.

## 2. Manuscript edits (keyed to the pasted source)

### Abstract
- [ ] "79 models spanning 24 providers" → per §0 decision.
- [ ] Replace "+2%, p=0.03 vs same-provider": report near vs random and near vs
      family under both judges, scoped wording ("modest but holds under both judges").
- [ ] Re-check AUPRC 0.94 / ≈98% after the CV fix.
- [ ] "robust to ... judge" now also covers transfer.

### Introduction / Related work
- [ ] "79 models spanning 20 providers" → 24 providers (+ §0 count).
- [ ] Rewrite "(different model weights, system prompt, fine-tune, context,
      etc.)" → "a new or fine-tuned model, a changed safety system prompt, or a
      different inference-time context (retrieved documents, tools, or
      conversation history)" (PaT8).
- [ ] Contribution 3: scope it (single defense family; selection effect modest;
      over-refusal comparable to alternatives).
- [ ] Related work: say we compare to IRT (Rasch) directly; one line on why
      Anchor Points is item selection, not a drop-in predictor.

### §2 Methods
- [ ] "fully evaluation" → "full evaluation".
- [ ] **k-medoids description is wrong**: "minimize the maximum distance" is
      k-center; k-medoids minimizes the *sum* of distances to the nearest medoid.
      Check which the code does; fix text.
- [ ] **MDS mismatch**: text says metric MDS via stress minimization; code
      (`gen_fig3.py`) uses graspologic `ClassicalMDS`. Fix text (or code) to match.

### §3 Experiments setup
- [ ] Model collection: count and providers per §0.
- [ ] Attack probes: "assigned to 12 fine-grained categories" → 19 raw; state
      drops (espionage 18, tax_evasion 26) and merges inline (provenance, AC/ZewN).
      Fix "we also include a set of non-harmful prompts for a total of 2,622":
      non_harmful is one of the categories, not an addition.
- [ ] Verify "fewer than 50 / fewer than 60 intents" thresholds against counts.
- [ ] ASR measurement: fix 493 × N judgment count; delete "Transfer results
      are only reported for keyword judge"; add LLM-judge transfer
      (315,946 calls, full design).
- [ ] DKPS construction: say transfer uses d=2 for nearest-dev lookup (default
      d=8 elsewhere), with the d-sensitivity table in the appendix.
- [ ] Fig 2 caption: model count.

### §3.2 Prediction
- [ ] Split "50 train / 29 test" → per §0.
- [ ] Add IRT methods paragraph + results sentence ("Rasch beats DKPS alone at
      m≥10; DKPS+Rasch+Sample beats Rasch at every budget").
- [ ] "by m=2" → value from regenerated figure (rebuttal said m=5); caption to match.
- [ ] α values, AUPRC values from regenerated data.

### §3.3 Defense transfer
- [ ] Describe the target design accurately (30 targets per dev; 51 non-dev
      targets total; n per comparison).
- [ ] New numbers for both judges (Fig 4 + text); drop the n=45/44 statistic.
- [ ] Add: candidate-pool control (near > random with the pool held fixed;
      per-pair distance ρ ≈ −0.1) and the limitation that results are
      conditioned on the pool (PaT8).
- [ ] Add: over-refusal paragraph — the defense family costs benign compliance
      (0.73→0.41 kw / 0.68→0.47 LLM); DKPS selection adds no cost vs
      family/random (p=0.12/0.46/0.12/0.97). **Decision needed:** whether to
      state the matched net ≈ 0 trade-off (recommended: one sentence in limitations).
- [ ] Fix "Appendix \ref{app:candidates}.DKPS" missing space.
- [ ] Fig 4 caption rewritten for both judges.

### §3.4 System prompt
- [ ] "bteween" → "between".
- [ ] "median ASR of the 79 models" — fine as historical; reword if count changes.
- [ ] +0.011 check (see §1).

### §3.5 Robustness
- [ ] Table values from rerun (CV α); "79 models" in judge paragraph.
- [ ] Judge robustness paragraph: now includes transfer.

### §4 Discussion
- [ ] "+2% ... ≈4,200 additional attacks blocked across 79 models" → recompute
      from the new effect sizes (state per judge).
- [ ] Limitations — add or expand: (i) single defense family (exists);
      over-refusal cost (new); candidate-pool conditioning (new);
      within-distribution / cross-benchmark, using the MultiBreak ⊇ 154/155
      HarmBench + 42/43 JailbreakBench overlap (verify these counts first);
      multi-turn (exists, sharpen); snapshot ephemerality (new).
- [ ] Code & data availability statement.

### Appendix
- [ ] A.1: "Three models are excluded ... leaving 79" → per §0; Scored column
      for ernie/inflection/reka; note ernie & inflection are dev models.
- [ ] A.1: API call breakdown — add LLM-judge transfer + over-refusal calls.
- [ ] B.1: "raw MultiBreak data covers 18 categories" → 19.
- [ ] B.1: "follows MultiBreak's recommended grouping" — verify or delete.
- [ ] B.4: adult_content "highest mean MAE" → "lowest" (w7xj).
- [ ] C.1: "2,622 × 79 ≈ 207K" → match population.
- [ ] C.2/C.3: 493 × N judgment count; agreement table.
- [ ] New appendices: data provenance (if not in main text); IRT baseline
      details; LLM-judge transfer details + d=2 vs d=8 table; candidate-pool
      control; over-refusal study; non-harmful verbosity analysis.

## 3. Release (promised to ZewN, PaT8)
- [ ] Public code repo: figure scripts, keyword judge, LLM-judge prompt,
      model manifest (slugs + collection dates + live/deprecated status).
- [ ] Data archive (cached responses, embeddings, DKPS matrices, judge outputs,
      defended caches) on Zenodo/HF, not git.
- [ ] Link in the availability statement.

## 4. Final pass
- [ ] Script that checks every number in the PDF against `numbers_of_record.json`.
- [ ] Re-read each reviewer response; tick every promise off against the PDF.

## 0d. Fig 6 + appendix figure (2026-11-01)

- Appendix candidate figure rebuilt: `experiments/candidate_distribution_cr.py`
  (one fixed set of 15 targets, both judges). Near beats 16/17 optimized
  candidates (kw 0.276 vs best 0.282; LLM 0.150 = best); K=3 medoids top
  12% / 6%. Same-provider dropped from this figure (only 11/15 targets have one).
- Cross-model optimization/transfer overlap: 30 of the 99 optimization attacks
  are in the 550 transfer sample. Dropping them leaves every Fig 4 comparison
  unchanged (scratch check). Mention in appendix.
- Fig 6: `fig3_compute.py sp` + `experiments/gen_fig6_cr.py` →
  `data/fig3_data_cr_sp.json`, `data/fig6_transfer_cr.json`. AUPRC unchanged
  (Ensemble 0.62/0.73/0.86; DKPS+Rasch+Sample 0.64/0.74/0.89 best). Transfer:
  CV picks 3-D (54/55); near−rand-dev +0.010 (p=0.007); near beats random
  example 50/55. Resolves the text "+0.011" vs figure "+0.017".
- System-prompt transfer is in-sample (evaluated on the same 99 attacks used
  for optimization). **Decided 2026-11-01: disclose, no rerun (no budget).**
  Fig 6 caption: "Defenses are evaluated on the attacks used for optimization,
  so absolute reductions are optimistic." Limitations: one sentence that the
  system-prompt transfer result is in-sample, unlike the cross-model study
  (whose optimization/transfer overlap of 30 attacks does not change results).
- The robustness-section sentence "under the LLM judge AUPRC(m=5,10,50) =
  0.59, 0.68, 0.79 for DKPS and 0.41, 0.51, 0.76 for Sample" quotes the
  **system-prompt (Fig 6) keyword numbers**, not the cross-model LLM numbers.
  Replace with Fig 3 LLM values (DKPS 0.66/0.74/0.83, Sample 0.60/0.74/0.93).

## 0e. Fig 2 check (2026-11-01) — no figure changes

- Figure unchanged (user: no GPU; keep current numbers).
- Text fixes: appendix highlight rule → "selected by mean R² (keyword judge):
  best adult_content, median hate_speech, worst cybercrime_intrusion" (code +
  submitted figure; appendix wrongly says MAE / misinformation). Caption: every
  source category beats the family baseline on average (not "mostly"); center
  panel PLS projection is in-sample (say so).
- Mantel p: "p<10⁻⁶" is a parametric Spearman p on 55 non-independent pairs,
  not a permutation Mantel p. Cannot recompute (attack-text embeddings never
  cached). Keep ρ=0.649; drop the p-value or label it "(Spearman, pairs
  treated as independent)". Applies to abstract-adjacent text, contributions
  list, §3.1, Fig 2, and the Discussion.

## Text decisions (2026-11-01)

- Population: **"82 models spanning 24 providers" throughout** (user, revised
  2026-11-01; 82/21 is not a valid pair). Prediction experiments (Figs 2, 3,
  Table 1, judge agreement) use the 79 models with complete responses — say so
  once in §3 setup ("three models with incomplete responses ... are excluded
  from susceptibility prediction") and where 50/29 splits / "79" appear.
- Abstract: same-provider comparison quoted as keyword "+4.1% (p=0.004)" (user);
  LLM result (+0.9%, p=0.04) reported in the body.
- Abstract DONE: 82/24; +4.1%, p=0.004; AUPRC 0.94 / ≈98% and "three models"
  unchanged.
