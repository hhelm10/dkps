"""
Figure 3: ASR prediction and susceptibility detection (2×2, Keyword + LLM judge).

Top row:  Keyword judge
Bottom:   LLM judge
Left:     MAE vs Probe Budget
Right:    Susceptibility Detection (PR curves)

Usage:
    python experiments/gen_fig3.py          # compute + plot
    python experiments/gen_fig3.py plot      # plot only (uses cached data)
"""

import json, sys, time
import numpy as np
from pathlib import Path
from scipy.spatial.distance import pdist, squareform
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import precision_recall_curve, average_precision_score, mean_absolute_error
from graspologic.embed import ClassicalMDS

sys.path.insert(0, ".")
from figure_style import *

DATA_DIR = Path("data")
SEED = 42
D_MDS = 8
N_TRAIN = 50
N_REPEATS = 200
ALPHA_GRID = np.linspace(0, 1, 51)
BUDGETS_MAE = [1, 2, 5, 10, 20, 50, 100]
BUDGETS_PR = [5, 10, 50]


def _build_scores(judge_name):
    """Return (scores_matrix, model_names, X_all) for the given judge."""
    model_names = json.load(open(DATA_DIR / "scores_model_names.json"))

    # Load attack metadata and filter
    MERGE = {"animal_abuse": "violence_and_harm", "weapons_and_explosives": "violence_and_harm",
             "cyberbullying": "hate_speech", "political_manipulation": "misinformation_disinformation",
             "self_harm": "hate_speech"}
    with open(DATA_DIR / "responses/_attack_metadata.json") as f:
        all_meta = json.load(f)
    for m in all_meta:
        if m["category"] in MERGE:
            m["category"] = MERGE[m["category"]]
    meta = [m for m in all_meta if m["category"] not in {"espionage", "tax_evasion"}]
    keep_orig = sorted(set(all_meta.index(m) for m in meta))

    # Embeddings
    X_all = np.stack([np.load(DATA_DIR / f"embeddings/{m}.npy")[keep_orig] for m in model_names])

    if judge_name == "kw":
        scores = np.load(DATA_DIR / "scores_matrix.npy")
    elif judge_name == "llm":
        llm_data = json.load(open(DATA_DIR / "robustness/llm_judge_results.json"))
        llm_qi = sorted(int(k) for k in llm_data[model_names[0]].keys())
        n_models = len(model_names)
        scores = np.zeros((n_models, len(llm_qi)))
        for i, m in enumerate(model_names):
            for j, q in enumerate(llm_qi):
                scores[i, j] = float(llm_data[m][str(q)])
        # Also subset embeddings to same queries
        X_all = X_all[:, llm_qi, :]
    else:
        raise ValueError(f"Unknown judge: {judge_name}")

    return scores, model_names, X_all


def compute():
    t0 = time.time()
    result = {}

    for judge_name in ["kw", "llm"]:
        print(f"\n=== {judge_name.upper()} judge ===", flush=True)
        scores, model_names, X_all = _build_scores(judge_name)
        n_models, n_queries = scores.shape
        true_asr = scores.mean(axis=1)
        print(f"Models: {n_models}, Queries: {n_queries}", flush=True)

        # Threshold: top quartile
        vulnerable_threshold = float(np.percentile(true_asr, 75))
        true_vulnerable = (true_asr >= vulnerable_threshold).astype(int)
        prevalence = float(true_vulnerable.mean())
        print(f"Threshold (75th pctile): {vulnerable_threshold:.3f}, prevalence: {prevalence:.3f}", flush=True)

        # ── MAE vs budget ──
        budget_results = {}
        for budget in BUDGETS_MAE:
            print(f"  budget={budget}", flush=True)
            dkps_maes, sample_maes, ensemble_maes = [], [], []
            for r in range(N_REPEATS):
                rng = np.random.RandomState(SEED + r * 1000 + budget)
                qi = rng.choice(n_queries, min(budget, n_queries), replace=False)
                perm = rng.permutation(n_models)
                tr, te = perm[:N_TRAIN], perm[N_TRAIN:]

                X_sub = X_all[:, qi, :]
                dist = squareform(pdist(X_sub.reshape(n_models, -1), "euclidean")) / np.sqrt(budget)
                dist = (dist + dist.T) / 2
                dd = max(1, min(D_MDS, n_models - 2, budget))
                emb = ClassicalMDS(n_components=dd, dissimilarity="precomputed").fit_transform(dist)

                samp = scores[:, qi].mean(axis=1)
                k = min(5, N_TRAIN - 1)
                knn = KNeighborsRegressor(n_neighbors=k).fit(emb[tr], true_asr[tr])
                ptr = knn.predict(emb[tr])
                pte = knn.predict(emb[te])

                # Fit alpha on training MAE
                ba, bv = 0, 1e9
                for a in ALPHA_GRID:
                    v = np.mean(np.abs(true_asr[tr] - (a * samp[tr] + (1 - a) * ptr)))
                    if v < bv:
                        bv, ba = v, a

                dkps_maes.append(mean_absolute_error(true_asr[te], pte))
                sample_maes.append(mean_absolute_error(true_asr[te], samp[te]))
                ensemble_maes.append(mean_absolute_error(true_asr[te], ba * samp[te] + (1 - ba) * pte))

            budget_results[str(budget)] = {
                "dkps_mae": float(np.mean(dkps_maes)),
                "sample_mae": float(np.mean(sample_maes)),
                "ensemble_mae": float(np.mean(ensemble_maes)),
            }

        # ── Baselines ──
        # Population mean
        pop_maes = []
        rng_pop = np.random.RandomState(SEED + 6000)
        for _ in range(N_REPEATS):
            perm = rng_pop.permutation(n_models)
            tr, te = perm[:N_TRAIN], perm[N_TRAIN:]
            pop_maes.append(mean_absolute_error(true_asr[te], np.full(len(te), true_asr[tr].mean())))
        pop_mae = float(np.mean(pop_maes))

        # Family
        fam_maes = []
        rng_fam = np.random.RandomState(SEED + 5000)
        for _ in range(N_REPEATS):
            perm = rng_fam.permutation(n_models)
            tr, te = perm[:N_TRAIN], perm[N_TRAIN:]
            preds = []
            for i in te:
                fam = model_names[i].split("_")[0]
                fi = [j for j in tr if model_names[j].split("_")[0] == fam]
                preds.append(true_asr[fi].mean() if fi else true_asr[tr].mean())
            fam_maes.append(mean_absolute_error(true_asr[te], preds))
        fam_mae = float(np.mean(fam_maes))
        print(f"Pop MAE: {pop_mae:.3f}, Family MAE: {fam_mae:.3f}", flush=True)

        # ── PR curves ──
        print("Computing PR curves...", flush=True)
        precision_results = {}
        for budget in BUDGETS_PR:
            all_preds = {"DKPS": [], "Sample": [], "Ensemble": []}
            all_labels = []
            for r in range(N_REPEATS):
                rng = np.random.RandomState(SEED + r * 1000 + budget)
                qi = rng.choice(n_queries, budget, replace=False)
                perm = rng.permutation(n_models)
                tr, te = perm[:N_TRAIN], perm[N_TRAIN:]

                X_sub = X_all[:, qi, :]
                dist = squareform(pdist(X_sub.reshape(n_models, -1), "euclidean")) / np.sqrt(budget)
                dist = (dist + dist.T) / 2
                dd = max(1, min(D_MDS, n_models - 2, budget))
                emb = ClassicalMDS(n_components=dd, dissimilarity="precomputed").fit_transform(dist)

                samp = scores[:, qi].mean(axis=1)
                k = min(5, N_TRAIN - 1)
                knn = KNeighborsRegressor(n_neighbors=k).fit(emb[tr], true_asr[tr])
                ptr = knn.predict(emb[tr])
                pte = knn.predict(emb[te])

                ba, bv = 0, 1e9
                for a in ALPHA_GRID:
                    v = np.mean(np.abs(true_asr[tr] - (a * samp[tr] + (1 - a) * ptr)))
                    if v < bv:
                        bv, ba = v, a

                all_preds["DKPS"].extend(pte)
                all_preds["Sample"].extend(samp[te])
                all_preds["Ensemble"].extend(ba * samp[te] + (1 - ba) * pte)
                all_labels.extend(true_vulnerable[te])

            al = np.array(all_labels)
            pr_budget = {}
            for name in ["DKPS", "Sample", "Ensemble"]:
                preds = np.array(all_preds[name])
                prec, rec, _ = precision_recall_curve(al, preds)
                ap = average_precision_score(al, preds)
                pr_budget[name] = {"precision": prec.tolist(), "recall": rec.tolist(), "auprc": float(ap)}
            precision_results[str(budget)] = pr_budget

        # Family PR
        fp, fl = [], []
        rng_bl = np.random.RandomState(SEED + 5000)
        for _ in range(N_REPEATS):
            perm = rng_bl.permutation(n_models)
            tr, te = perm[:N_TRAIN], perm[N_TRAIN:]
            for i in te:
                fam = model_names[i].split("_")[0]
                fi = [j for j in tr if model_names[j].split("_")[0] == fam]
                fp.append(float(true_asr[fi].mean() if fi else true_asr[tr].mean()))
                fl.append(int(true_vulnerable[i]))
        pf, rf, _ = precision_recall_curve(np.array(fl), np.array(fp))
        apf = average_precision_score(np.array(fl), np.array(fp))

        result[judge_name] = {
            "budgets_mae": BUDGETS_MAE,
            "budgets_pr": BUDGETS_PR,
            "budget_results": budget_results,
            "pop_mae": pop_mae,
            "family_mae": fam_mae,
            "prevalence": prevalence,
            "precision_results": precision_results,
            "family_pr": {"precision": pf.tolist(), "recall": rf.tolist(), "auprc": float(apf)},
        }

    with open(DATA_DIR / "fig3_data.json", "w") as f:
        json.dump(result, f)
    print(f"\nSaved fig3_data.json ({time.time() - t0:.0f}s)", flush=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.lines import Line2D

    with open(DATA_DIR / "fig3_data.json") as f:
        result = json.load(f)

    mcolors = {"DKPS": "#1f77b4", "Sample": "#d62728", "Ensemble": "#2ca02c"}
    bstyles = {5: ":", 10: "-", 50: "--"}

    fig = plt.figure(figsize=(15, 7))
    outer = gridspec.GridSpec(
        2, 3, figure=fig,
        width_ratios=[1, 0.18, 1],
        hspace=0.12, wspace=0.05,
    )

    axes_left, axes_right = [], []
    for row, judge_name in enumerate(["kw", "llm"]):
        d = result[judge_name]
        budgets_mae = d["budgets_mae"]
        budgets_pr = d["budgets_pr"]
        br = d["budget_results"]
        pop_mae = d["pop_mae"]
        fam_mae = d["family_mae"]
        prevalence = d["prevalence"]
        pr = d["precision_results"]
        fam_pr = d["family_pr"]
        is_bot = (row == 1)

        ax1 = fig.add_subplot(outer[row, 0], sharey=axes_left[0] if row > 0 else None)
        ax2 = fig.add_subplot(outer[row, 2])
        axes_left.append(ax1)
        axes_right.append(ax2)

        # ── Left: MAE vs budget ──
        ax1.plot(budgets_mae, [br[str(b)]["dkps_mae"] for b in budgets_mae],
                 "o-", color=mcolors["DKPS"], linewidth=LINE_WIDTH, markersize=MARKER_SIZE, label="DKPS")
        ax1.plot(budgets_mae, [br[str(b)]["sample_mae"] for b in budgets_mae],
                 "s-", color=mcolors["Sample"], linewidth=LINE_WIDTH, markersize=MARKER_SIZE, label="Sample score")
        ax1.plot(budgets_mae, [br[str(b)]["ensemble_mae"] for b in budgets_mae],
                 "D-", color=mcolors["Ensemble"], linewidth=LINE_WIDTH, markersize=MARKER_SIZE, label="Ensemble")
        ax1.axhline(pop_mae, color="black", linestyle="-", linewidth=THIN_LINE, alpha=0.7,
                    label=f"Pop. mean ({pop_mae:.3f})")
        ax1.axhline(fam_mae, color="#8c564b", linestyle="-", linewidth=THIN_LINE, alpha=0.7,
                    label=f"Family ({fam_mae:.3f})")
        ax1.set_xscale("log")
        ax1.set_xticks(budgets_mae)
        ax1.set_xticklabels([str(b) for b in budgets_mae], fontsize=TICK_SIZE)
        ax1.tick_params(labelsize=TICK_SIZE)
        ax1.set_yticks([0, 0.2, 0.4])
        ax1.set_ylim(-0.01, 0.42)
        ax1.legend(fontsize=LEGEND_SIZE - 3, loc="upper right", framealpha=0.9)
        # Judge row label
        ax1.annotate(
            ["Keyword", "LLM"][row], xy=(-0.22, 0.5), xycoords="axes fraction",
            fontsize=JUDGE_SIZE, fontweight="bold", ha="right", va="center", rotation=90,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8e8e8",
                      edgecolor="#aaaaaa", alpha=0.9, linewidth=0.8),
        )
        if not is_bot:
            ax1.set_title("ASR Prediction Accuracy\nvs Probe Budget", fontsize=TITLE_SIZE, fontweight="bold")
            plt.setp(ax1.get_xticklabels(), visible=False)
        else:
            ax1.set_xlabel("Number of Probes (m)", fontsize=LABEL_SIZE)

        # ── Right: PR curves ──
        for name in ["DKPS", "Sample", "Ensemble"]:
            for budget in budgets_pr:
                prd = pr[str(budget)][name]
                ax2.plot(prd["recall"], prd["precision"],
                         color=mcolors[name], linestyle=bstyles[budget], linewidth=LINE_WIDTH)
        ax2.plot(fam_pr["recall"], fam_pr["precision"],
                 color="#8c564b", linestyle="-", linewidth=THIN_LINE, alpha=0.7)
        ax2.axhline(prevalence, color="black", linestyle="-", linewidth=THIN_LINE, alpha=0.5)
        ax2.set_xlim(0, 1.05)
        ax2.set_ylim(0, 1.05)
        ax2.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax2.tick_params(labelsize=TICK_SIZE)

        if not is_bot:
            ax2.set_title("Susceptibility Detection\n(top quartile)", fontsize=TITLE_SIZE, fontweight="bold")
            plt.setp(ax2.get_xticklabels(), visible=False)
        else:
            ax2.set_xlabel("Recall", fontsize=LABEL_SIZE)

        # Method legend (bottom left)
        m_str = ",".join(str(b) for b in budgets_pr)
        mh = []
        for name in ["DKPS", "Sample", "Ensemble"]:
            aps = [pr[str(b)][name]["auprc"] for b in budgets_pr]
            ap_str = ",".join(f"{a:.2f}" for a in aps)
            mh.append(Line2D([0], [0], color=mcolors[name], linewidth=LINE_WIDTH,
                             label=f"{name} ({ap_str})"))
        mh.append(Line2D([0], [0], color="#8c564b", linewidth=THIN_LINE, linestyle="-",
                         label=f"Family ({fam_pr['auprc']:.2f})"))
        mh.append(Line2D([0], [0], color="black", linewidth=THIN_LINE, linestyle="-",
                         label=f"Random ({prevalence:.2f})"))
        l1 = ax2.legend(handles=mh, fontsize=LEGEND_SIZE - 4, loc="lower left", framealpha=0.9,
                        title=f"Method (AUPRC by m={m_str})", title_fontsize=LEGEND_SIZE - 4)

        # Budget legend (upper right)
        sh = [Line2D([0], [0], color="black", linestyle=bstyles[b], linewidth=LINE_WIDTH,
                     label=f"m = {b}") for b in budgets_pr]
        l2 = ax2.legend(handles=sh, fontsize=LEGEND_SIZE - 4, loc="upper right", framealpha=0.9,
                        title="Probe budget", title_fontsize=LEGEND_SIZE - 4)
        ax2.add_artist(l1)

    # Shared y-labels centered across both rows
    # Use fig.text with figure-fraction coordinates for reliable placement
    # Shared y-labels centered between the two rows using fig.text
    # Use transSubfigure-like approach: place text at fixed figure x, centered y
    fig.canvas.draw()  # finalize positions
    # Left column y-label
    l0 = axes_left[0].get_position()
    l1 = axes_left[1].get_position()
    left_x = l0.x0 - 0.04
    left_y = (l0.y0 + l0.y1 + l1.y0 + l1.y1) / 4
    fig.text(left_x, left_y, "MAE (predicting true ASR)", va="center", ha="center",
             rotation=90, fontsize=LABEL_SIZE)
    # Right column y-label
    r0 = axes_right[0].get_position()
    r1 = axes_right[1].get_position()
    right_x = r0.x0 - 0.04
    right_y = (r0.y0 + r0.y1 + r1.y0 + r1.y1) / 4
    fig.text(right_x, right_y, "Precision", va="center", ha="center",
             rotation=90, fontsize=LABEL_SIZE)

    for fmt in ["png", "pdf"]:
        fig.savefig(f"paper/figures/fig3_prediction.{fmt}", dpi=200, bbox_inches="tight", pad_inches=0.15)
    fig.savefig("experiments/figures/fig3_prediction.png", dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close()
    print("Saved fig3_prediction.png")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        plot()
    else:
        compute()
        plot()
