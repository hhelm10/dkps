"""Appendix F table: gain of nearest-neighbor transfer over same-family (30 targets) and random-dev
(51 targets) transfer, by the space used to find the nearest development model, both judges
(one-sided paired Wilcoxon p). Cheap: computes from data/llm_judge_transfer.json and writes
data/transfer_dims.json + artifacts/jailbreak_appendixF_transfer_dims.tex.

Run:  python scripts/jailbreak_appendixF_transfer_dims.py
"""
import json

import jailbreak_common as C  # pins cwd to projects/jailbreak, sets sys.path
import numpy as np
from graspologic.embed import ClassicalMDS
from scipy.spatial.distance import pdist, squareform
from scipy.stats import wilcoxon

res = json.load(open("data/llm_judge_transfer.json"))
names = json.load(open("data/dkps/model_names.json"))
idx = {m: i for i, m in enumerate(names)}
Dfull = np.load("data/dkps/distance_overall.npy")
tr = {j: {} for j in ("kw", "llm")}
for j in tr:
    for k, v in res[f"{j}_transfer"].items():
        d, t = k.split("|")
        tr[j].setdefault(t, {})[d] = v
und = {j: res[f"{j}_undefended"] for j in tr}
# one content-filter rule (keyword-based) so both judges share identical dev sets
avail = {t: [d for d, x in a.items() if not (x == 0.0 and und["kw"][t] > 0.3)] for t, a in tr["kw"].items()}
targets = sorted(t for t, a in avail.items() if len(a) >= 3)
fam_of = lambda m: m.split("_")[0]

spaces = {str(d): squareform(pdist(ClassicalMDS(n_components=d, dissimilarity="precomputed").fit_transform(Dfull)))
          for d in (1, 2, 3, 4, 8, 16)}
spaces["full"] = Dfull
out = {}
for s, S in spaces.items():
    out[s] = {}
    for j in ("kw", "llm"):
        nf, ff, nr, rr = [], [], [], []
        for t in targets:
            near = und[j][t] - tr[j][t][min(avail[t], key=lambda d: S[idx[t], idx[d]])]
            nr.append(near)
            rr.append(und[j][t] - np.mean([tr[j][t][d] for d in avail[t]]))
            fam = [d for d in avail[t] if fam_of(d) == fam_of(t)]
            if fam:
                nf.append(near)
                ff.append(und[j][t] - np.mean([tr[j][t][d] for d in fam]))
        nf, ff, nr, rr = map(np.array, (nf, ff, nr, rr))
        out[s][j] = {"near_minus_family": float((nf - ff).mean()), "p_family": float(wilcoxon(nf, ff, alternative="greater").pvalue),
                     "n_family": len(nf), "near_minus_random": float((nr - rr).mean()),
                     "p_random": float(wilcoxon(nr, rr, alternative="greater").pvalue), "n": len(nr)}
json.dump(out, open("data/transfer_dims.json", "w"), indent=1)


def fmt(v, p):
    ps = "$<$0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.05 else f"{p:.2f}" if p >= 0.1 else f"{p:.3f}")
    return f"$+${v:.3f} ({ps})" if v >= 0 else f"$-${-v:.3f} ({ps})"


lines = [r"\begin{tabular}{lcccc}", r"\toprule", r"& \multicolumn{2}{c}{Keyword} & \multicolumn{2}{c}{LLM} \\",
         r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
         r"Space & near $-$ family & near $-$ random & near $-$ family & near $-$ random \\", r"\midrule"]
for s in ("1", "2", "3", "4", "8", "16", "full"):
    lab = r"$\widehat{D}$" if s == "full" else f"$d={s}$"
    c = out[s]
    lines.append(f"{lab} & {fmt(c['kw']['near_minus_family'], c['kw']['p_family'])} & {fmt(c['kw']['near_minus_random'], c['kw']['p_random'])}"
                 f" & {fmt(c['llm']['near_minus_family'], c['llm']['p_family'])} & {fmt(c['llm']['near_minus_random'], c['llm']['p_random'])} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", ""]
C.save_text_artifact("jailbreak_appendixF_transfer_dims", "tex", "\n".join(lines))
