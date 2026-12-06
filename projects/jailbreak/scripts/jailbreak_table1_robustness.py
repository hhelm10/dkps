"""Table 1: DKPS / Ensemble gain over the Sample score across DKPS dimension d (nomic) and embedding
model (d=8), keyword judge, m in {5, 10, 50}. Ensemble weight chosen by 5-fold out-of-fold CV.

Render (default, reads data/robustness.json):   python scripts/jailbreak_table1_robustness.py
Recompute (~30 min, needs data/embeddings_robustness/):
                                                python scripts/jailbreak_table1_robustness.py compute
"""
import json
import sys

import jailbreak_common as C  # pins cwd to projects/jailbreak, sets sys.path

if "compute" in sys.argv[1:]:
    C.run_step("robustness_compute.py")

res = json.load(open("data/robustness.json"))
DIMS = [1, 2, 4, 8, 16]
EMB = [("nomic", r"\texttt{\textbf{nomic}}"), ("bge-large", r"\texttt{bge-lg}"), ("openai-small", r"\texttt{oai-sm}"),
       ("openai-large", r"\texttt{oai-lg}"), ("gemini", r"\texttt{gemini}")]
cols = [f"nomic|d{d}" for d in DIMS] + [f"{e}|d8" for e, _ in EMB]
bold = {"nomic|d8"}


def cell(key, m, method):
    c = res[key][str(m)]
    v = c["sample"] - c[method]
    s = f"$+${v:.3f}" if v >= 0 else f"$-${-v:.3f}"
    return r"\textbf{" + s + "}" if key in bold else s


rows = []
for label, method in (("DKPS", "dkps"), ("Ensemble", "ens_cv")):
    rows.append(r"\multicolumn{11}{l}{\textit{" + label + r"}} \\")
    for m in (5, 10, 50):
        cells = [cell(k, m, method) for k in cols]
        rows.append(f"$m={m}$" + " & " + " & ".join(cells[:5]) + "\n        & " + " & ".join(cells[5:]) + r" \\")
    if label == "DKPS":
        rows.append(r"\midrule")
header = "\n".join([
    r"\begin{tabular}{lcccccccccc}", r"\toprule",
    r"& \multicolumn{5}{c}{\textit{DKPS dimensionality} (\texttt{nomic})}",
    r"& \multicolumn{5}{c}{\textit{Embedding model} ($d=8$)} \\",
    r"\cmidrule(lr){2-6} \cmidrule(lr){7-11}",
    "& " + " & ".join(f"$d={d}$" if d != 8 else r"$\mathbf{d=8}$" for d in DIMS) + "\n& " + " & ".join(n for _, n in EMB) + r" \\",
    r"\midrule"])
tex = header + "\n" + "\n".join(rows) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n"
C.save_text_artifact("jailbreak_table1_robustness", "tex", tex)
