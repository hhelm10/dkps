# Robustness Table: MAE across Embedder and MDS Dimensionality

## Varying MDS dimensionality (nomic embedder)

| m | d=1 DKPS | d=1 Ens | d=2 DKPS | d=2 Ens | d=4 DKPS | d=4 Ens | **d=8 DKPS** | **d=8 Ens** | d=16 DKPS | d=16 Ens |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 0.155 | 0.118 | 0.143 | 0.114 | 0.131 | 0.112 | **0.129** | **0.111** | 0.129 | 0.111 |
| 10 | 0.152 | 0.092 | 0.140 | 0.089 | 0.119 | 0.088 | **0.113** | **0.086** | 0.113 | 0.086 |
| 50 | 0.142 | 0.047 | 0.136 | 0.047 | 0.105 | 0.048 | **0.096** | **0.047** | 0.103 | 0.047 |

## Varying embedder (d=8)

| m | nomic DKPS | nomic Ens | bge-lg DKPS | bge-lg Ens | oai-sm DKPS | oai-sm Ens | oai-lg DKPS | oai-lg Ens | gemini DKPS | gemini Ens |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 0.129 | 0.111 | 0.133 | 0.112 | 0.124 | 0.108 | 0.122 | 0.107 | 0.125 | 0.109 |
| 10 | 0.113 | 0.086 | 0.118 | 0.088 | 0.113 | 0.087 | 0.110 | 0.086 | 0.114 | 0.087 |
| 50 | 0.096 | 0.047 | 0.099 | 0.047 | 0.097 | 0.047 | 0.095 | 0.047 | 0.097 | 0.047 |

Bold columns are the default configuration (nomic, d=8) used throughout the paper.

## MAE reduction vs Sample Score: MAE(Sample) − MAE(Method)

Positive = method improves over sample score alone; negative = method is worse.

### Varying d (nomic)

| m | d=1 DKPS | d=1 Ens | d=2 DKPS | d=2 Ens | d=4 DKPS | d=4 Ens | **d=8 DKPS** | **d=8 Ens** | d=16 DKPS | d=16 Ens |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | +0.005 | +0.043 | +0.018 | +0.046 | +0.029 | +0.049 | **+0.031** | **+0.049** | +0.031 | +0.049 |
| 10 | −0.045 | +0.015 | −0.033 | +0.018 | −0.012 | +0.020 | **−0.006** | **+0.022** | −0.005 | +0.022 |
| 50 | −0.093 | +0.002 | −0.087 | +0.002 | −0.056 | +0.001 | **−0.047** | **+0.002** | −0.054 | +0.002 |

### Varying embedder (d=8)

| m | nomic DKPS | nomic Ens | bge-lg DKPS | bge-lg Ens | oai-sm DKPS | oai-sm Ens | oai-lg DKPS | oai-lg Ens | gemini DKPS | gemini Ens |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | +0.031 | +0.049 | +0.027 | +0.048 | +0.036 | +0.052 | +0.038 | +0.053 | +0.035 | +0.052 |
| 10 | −0.006 | +0.022 | −0.011 | +0.020 | −0.006 | +0.021 | −0.003 | +0.021 | −0.007 | +0.020 |
| 50 | −0.047 | +0.002 | −0.050 | +0.002 | −0.048 | +0.002 | −0.045 | +0.002 | −0.048 | +0.002 |

**Key findings:**
- DKPS MAE is minimized at d=8; d>8 overfits slightly at m=50.
- Ensemble MAE converges to ~0.047 at m=50 regardless of embedder or d.
- All embedders produce qualitatively similar geometry; openai-large is marginally best for DKPS.
- DKPS alone improves over sample score only at small m (m=5). At larger m, sample score dominates DKPS.
- Ensemble always improves over sample score, with the largest gain at small m (+0.05 at m=5).
