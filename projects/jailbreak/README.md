# jailbreak — Behavioral geometry for jailbreak susceptibility and defense transfer

NeurIPS 2026 paper (accepted, poster): DKPS behavioral geometry of 82 models (24 providers)
and 100 system-prompt variants of `gemma-3-4b-it`, used for query-efficient jailbreak
susceptibility prediction and for choosing which development model's optimized in-context
defense to transfer. Migrated from the standalone `helivan-research/jailbreak-dkps` repo
(branch `rebuttal-neurips`, camera-ready state).

```
projects/jailbreak/
  scripts/     one script per artifact (below), jailbreak_common.py, step scripts,
               the jailbreak_dkps/ package, legacy/ (superseded submission-era figure scripts)
  artifacts/   generated figures/tables (canonical names; git = versioning)
  writing/     notes/ (camera-ready plan, rebuttal write-ups, lay summary), pilot/ (early draft tex)
  data/        small cached result files the scripts render from (committed)
```

**Working directory.** `jailbreak_common.py` pins the cwd to `projects/jailbreak/` (not the
repo root, unlike trubric): every step script uses project-relative paths (`data/...`).
Run everything as `python scripts/<script>.py` from `projects/jailbreak/`; the artifact
scripts can be run from anywhere.

## Artifacts

Paper (camera-ready numbering) and poster. Default invocation renders from the cached JSON;
compute stages rewrite the cache first.

| Artifact | Script | Compute stages |
|---|---|---|
| Fig 1: behavioral geometry | `jailbreak_figure1_geometry.py` | `compute` (MAE cache); semantic distances cached in `data/semantic_distance.json` |
| Fig 2: ASR prediction + detection | `jailbreak_figure2_prediction.py` | `compute` (~10 min/judge) |
| Fig 3: defense transfer | `jailbreak_figure3_transfer.py` | `cv`, `compute` (~2 min) |
| Fig 4: system-prompt study | `jailbreak_figure4_system_prompt.py` | `compute` (~12 min, `--pr-all`) |
| Table 1: robustness | `jailbreak_table1_robustness.py` | `compute` (~30 min, needs embedder set) |
| App. D: defense candidates | `jailbreak_appendixD_candidates.py` | single pass (cheap) |
| App. F: transfer by lookup space | `jailbreak_appendixF_transfer_dims.py` | single pass (cheap) |
| Poster A–E | `jailbreak_poster{A_map,B_prediction,C_transfer,D_coverage,E_within_model}.py` | render-only |

Protocol: 79 models with complete responses for prediction (82 for geometry, clustering and
transfer); 200 random 50/29 splits; classical MDS, d=8, k=5 kNN; Ensemble weight and
DKPS+Rasch+Sample weights by 5-fold out-of-fold CV. Transfer: 51 non-development targets;
nearest-dev space chosen by nested leave-one-target-out CV (keyword: d=2, LLM: full D);
distance panel on the full DKPS distance; matched target sets for every comparison (30 with a
same-provider dev; 15 with every dev for coverage). Both judges throughout (keyword,
GPT-4o-mini). All decisions and numbers: `writing/notes/camera_ready_plan.md`.

## Step scripts

- **Data pipeline:** `build_dataset`, `label_intents`, `define_categories`, `collect_responses`,
  `embed_responses`, `compute_dkps`, `measure_asr`, `run_pipeline`, `analyze`,
  `reconstruct_responses`, `embedder_expansion`, `robustness_checks`, `dim_sweep`,
  `cluster_analysis`, `llm_judge_validation`.
- **Defense experiments:** `defense_transfer`, `defense_transfer_v2`, `defense_fill_paired`,
  `system_prompt_study`.
- **Rebuttal / camera-ready analyses:** `llm_judge_defense_transfer`, `llm_judge_random_baseline`,
  `transfer_dim_cv`, `transfer_dim_sweep`, `transfer_compute`, `prediction_compute`,
  `robustness_compute`, `irt_2pl`, `irt_baseline`, `defense_transfer_robustness`,
  `candidate_pool_control`, `benign_utility`, `transfer_benign_utility`, `utility_tradeoff`,
  `reopt_pilot`, `reopt_full`, `reopt_tau`, `reopt_pop`.

Step scripts that call APIs (OpenRouter generation, GPT-4o-mini judging) read keys from the
repo-level `.env` and cache every call under `projects/jailbreak/.cache/`.

## Raw data

Committed: small result JSONs, the DKPS distance/embedding matrices (`data/dkps/`), the
per-probe keyword-judge matrix (`data/scores_matrix.npy`) and attack metadata. Not committed
(see `.gitignore`): per-model responses (`data/responses/*.json`, ~340 MB), response embeddings
(`data/embeddings/`, ~640 MB; `data/embeddings_robustness/`, ~13 GB), the system-prompt study's
responses and embeddings (~1.4 GB), bulk intermediates (`model_results.json`,
`processed_dataset.json`, `combined_file.json`) and the API caches (`.cache/`, several GB).
Every reported number is a deterministic function of the cached responses; to reproduce
compute stages, place those files at the same paths (locally they are symlinks into the
original `jailbreak-dkps` checkout).

## Known gaps

- Fig 1's semantic distances (Mantel panel) are cached in `data/semantic_distance.json`; the
  per-attack nomic embeddings behind them are cached locally (`data/attack_text_embeddings_nomic.npy`,
  gitignored) and are only recomputed if the attack texts change. Re-embedding needs
  `einops`, `transformers==4.44.2`, `sentence-transformers==3.0.1` (nomic's remote code breaks on
  newer transformers); it runs on CPU in a few minutes. Mantel rho = 0.649 reproduces exactly;
  the correct (label-permutation) p is 3.9e-4, replacing the parametric "p < 1e-6".
- The system-prompt transfer result is evaluated on the same 99 attacks used for defense
  optimization (disclosed in the paper).
- `scripts/legacy/` keeps the submission-era figure scripts for history; they read caches
  that no longer exist under those names and are not expected to run.
