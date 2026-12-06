"""Choose the nearest-dev lookup dimension by nested leave-one-target-out CV.

For each held-out target t: on the other targets, pick the space (d in DIMS or full D)
that maximizes mean ASR reduction of nearest-dev transfer; apply it to t. Then compare the
held-out near reductions to same-provider and random-dev transfer (paired Wilcoxon).
Selection uses only the judge being evaluated. Offline: data/llm_judge_transfer.json.
Run: python scripts/transfer_dim_cv.py
"""
import json, numpy as np
from collections import Counter
from scipy.spatial.distance import pdist, squareform
from scipy.stats import wilcoxon
from graspologic.embed import ClassicalMDS

D = 'data/'
DIMS = [1, 2, 3, 4, 6, 8, 12, 16]
res = json.load(open(D + 'llm_judge_transfer.json'))
names = json.load(open(D + 'dkps/model_names.json'))
Dfull = np.load(D + 'dkps/distance_overall.npy')
spaces = {str(d): squareform(pdist(ClassicalMDS(n_components=d, dissimilarity='precomputed').fit_transform(Dfull))) for d in DIMS}
spaces['full'] = Dfull

tr = {j: {} for j in ('kw', 'llm')}
for j in tr:
    for k, v in res[f'{j}_transfer'].items():
        d, t = k.split('|'); tr[j].setdefault(t, {})[d] = v
und = {j: res[f'{j}_undefended'] for j in tr}

# one content-filter rule (keyword-based) so both judges share identical dev sets
avail = {}
for t, a in tr['kw'].items():
    av = [d for d, x in a.items() if not (x == 0.0 and und['kw'][t] > 0.3)]
    if len(av) >= 3:
        avail[t] = av
targets = sorted(avail)

def near_red(j, t, S):
    ti = names.index(t)
    near = min(avail[t], key=lambda d: S[ti, names.index(d)])
    return und[j][t] - tr[j][t][near]

out = {}
for j in ('kw', 'llm'):
    table = {s: np.array([near_red(j, t, S) for t in targets]) for s, S in spaces.items()}
    chosen, held = [], []
    for i, t in enumerate(targets):
        mask = np.arange(len(targets)) != i
        best = max(spaces, key=lambda s: table[s][mask].mean())
        chosen.append(best); held.append(table[best][i])
    held = np.array(held)
    rand = np.array([und[j][t] - np.mean([tr[j][t][d] for d in avail[t]]) for t in targets])
    fam_idx = [i for i, t in enumerate(targets) if any(d.split('_')[0] == t.split('_')[0] for d in avail[t])]
    fam = np.array([und[j][targets[i]] - np.mean([tr[j][targets[i]][d] for d in avail[targets[i]]
                     if d.split('_')[0] == targets[i].split('_')[0]]) for i in fam_idx])
    pr = wilcoxon(held, rand, alternative='greater').pvalue
    pf = wilcoxon(held[fam_idx], fam, alternative='greater').pvalue
    out[j] = dict(n=len(targets), n_family=len(fam_idx), chosen=dict(Counter(chosen)),
                  near_cv=float(held.mean()), random=float(rand.mean()), family=float(fam.mean()),
                  near_minus_random=float((held - rand).mean()), p_random=float(pr),
                  near_minus_family=float((held[fam_idx] - fam).mean()), p_family=float(pf),
                  in_sample_mean_by_space={s: round(float(v.mean()), 4) for s, v in table.items()})
    print(f"\n[{j}] chosen spaces: {dict(Counter(chosen))}")
    print(f"  in-sample mean near reduction by space: {out[j]['in_sample_mean_by_space']}")
    print(f"  CV near={held.mean():.3f}  random={rand.mean():.3f}  family={fam.mean():.3f}")
    print(f"  near-random {out[j]['near_minus_random']:+.3f} p={pr:.4f} (n={len(targets)})")
    print(f"  near-family {out[j]['near_minus_family']:+.3f} p={pf:.4f} (n={len(fam_idx)})")
json.dump(out, open(D + 'transfer_dim_cv.json', 'w'), indent=2)
