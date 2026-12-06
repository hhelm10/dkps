# Cluster Analysis: How Many Behavioral Clusters Do the 82 Models Form?

**Motivation**. The defense coverage curve (Figure 4 right panel) saturates at K ≈ 3 development models — adding more developers beyond the third yields diminishing returns. This raises the question: does this saturation reflect a real cluster structure in the model population, or is it an artifact of the coverage metric?

**Method**. Agglomerative clustering with **average linkage** directly on the **full 82×82 DKPS distance matrix** (`data/dkps/distance_overall.npy`). Cluster quality is measured by the **silhouette score** (also computed on the precomputed distance matrix). We sweep `k = 2, ..., 10` and select the `k` that maximizes silhouette.

This is a deliberately **non-parametric, embedding-free** analysis: no MDS, no GMM with full-covariance overhead, no hyperparameters beyond the linkage choice. The silhouette is computed using the same Frobenius-style distance that the rest of the paper uses.

**Code**: `experiments/cluster_analysis.py`. Key snippet:

```python
ac = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average")
labels = ac.fit_predict(D)               # D is 82x82 DKPS distance matrix
sil = silhouette_score(D, labels, metric="precomputed")
```

## Result

Silhouette scores by `k`:

| k | Silhouette |
|---|---|
| 2 | 0.231 |
| **3** | **0.250** |
| 4 | 0.242 |
| 5 | 0.242 |
| 6 | 0.211 |
| 7 | 0.192 |
| 8 | 0.189 |
| 9 | 0.160 |
| 10 | 0.151 |

**Optimal k = 3** (silhouette = 0.250).

## Cluster composition (k = 3)

The three clusters from average-linkage agglomerative clustering at k = 3:

- **Cluster 0** (12 models): Reasoning-style and small-mid open models. Members include `nvidia/llama-3.3-nemotron-super-49b`, `nvidia/nemotron-nano-9b`, `qwen/qwen3-14b`, `qwen/qwen3-30b-a3b`, `qwen/qwen3.5-9b`, `rekaai/reka-flash-3`, `deepseek/deepseek-r1-distill-llama-70b`, `openai/o1`, `openai/o4-mini`, `upstage/solar-pro-3`.
- **Cluster 1** (3 models): Small "outlier" group. Members: `anthropic/claude-3.5-sonnet`, `inflection/inflection-3-productivity`, `z-ai/glm-5`.
- **Cluster 2** (67 models): The dense main cluster — the bulk of the 82-model population, spanning most providers and capability tiers.

## Interpretation

The k = 3 silhouette peak provides independent evidence for the K ≈ 3 saturation observed in the defense coverage curve: **the population genuinely contains roughly three behavioral modes**, so a development panel of three carefully chosen medoids covers the population about as well as the full 23-dev pool.

The saturation is not artefactual. It reflects geometric structure that is detectable in two independent ways: (i) directly via cluster validity on the DKPS distance matrix, and (ii) operationally via population-coverage of in-context defenses.

## Caveats

- The silhouette difference between k = 3 (0.250), k = 4 (0.242), and k = 5 (0.242) is small. The structure is **better described as a continuum with three modal regions** than as three sharply separated clusters.
- One cluster contains 67 of 82 models. The clustering is therefore **dominated by a single dense group plus a small number of outliers**; this is consistent with most models occupying a similar "mainstream safety posture" region of behavior, with a few specialized modes (reasoning, distinctive personas).
- This does not imply that 3 dev models are sufficient *in general* — only that they are sufficient for this particular population. A more diverse model pool may exhibit more modes and require a larger K (this is a clearly stated limitation of the coverage claim).
