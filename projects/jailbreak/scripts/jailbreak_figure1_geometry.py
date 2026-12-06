"""Figure 1: the behavioral geometry encodes safety-relevant structure (79 models, keyword top / LLM bottom).
Left: 2-d DKPS (adult_content source) and the Mantel comparison of semantic vs behavioral distances;
center: in-sample PLS projections vs overall ASR; right: per-source-category MAE distributions.

Render (default):            python scripts/jailbreak_figure1_geometry.py
Recompute MAE cache first:   python scripts/jailbreak_figure1_geometry.py compute   (writes data/fig2_mae_data.json)

Semantic distances come from data/semantic_distance.json (committed); the per-attack embeddings are cached locally in
data/attack_text_embeddings_nomic.npy. Only if both are missing or stale is nomic-embed-text re-run. Mantel rho = 0.649,
permutation p = 3.9e-4 (100k label permutations; the figure uses 20k), i.e. p < 0.001.
"""
import jailbreak_common as C  # pins cwd to projects/jailbreak, sets sys.path


import json, sys, time
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from scipy.spatial.distance import cosine, pdist, squareform
from scipy.stats import spearmanr
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.cross_decomposition import PLSRegression
from graspologic.embed import ClassicalMDS

from figure_style import *

DATA_DIR = Path("data")
SEED = 42
N_SPLITS = 20


SEM_MODEL = "nomic-ai/nomic-embed-text-v1.5"
SEM_CACHE = DATA_DIR / "semantic_distance.json"           # 11x11 category distances (committed)
EMB_CACHE = DATA_DIR / "attack_text_embeddings_nomic.npy"  # per-attack embeddings (local only; *.npy is gitignored)


def semantic_distances(texts, cats, fg_cats):
    """Cosine distances between category centroids of attack-text embeddings.

    Uses, in order: the committed distance cache, the local embedding cache, or a fresh
    sentence-transformers encode (which then writes both caches). A cache is only used when it
    was built from exactly these attack texts and this category order (checked by hash)."""
    import hashlib
    key = hashlib.sha256(("\x00".join(texts) + "\x01" + "\x00".join(fg_cats)).encode()).hexdigest()
    if SEM_CACHE.exists():
        c = json.load(open(SEM_CACHE))
        if c["texts_sha256"] == key and c["categories"] == list(fg_cats):
            return np.array(c["distance"])
        print("semantic_distance.json is stale (attack texts or categories changed); recomputing")
    meta_path = EMB_CACHE.with_suffix(".json")
    if EMB_CACHE.exists() and meta_path.exists() and json.load(open(meta_path)).get("texts_sha256") == key:
        embs = np.load(EMB_CACHE)
    else:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(SEM_MODEL, trust_remote_code=True, device=None)
        embs = st.encode(texts, batch_size=64, convert_to_numpy=True, show_progress_bar=False)
        np.save(EMB_CACHE, embs.astype(np.float32))
        json.dump({"model": SEM_MODEL, "texts_sha256": key, "n": len(texts)}, open(meta_path, "w"), indent=1)
        print(f"cached attack-text embeddings -> {EMB_CACHE}")
    centroids = {cat: embs[[i for i, c in enumerate(cats) if c == cat]].mean(axis=0) for cat in fg_cats}
    nc = len(fg_cats)
    D = np.array([[cosine(centroids[fg_cats[i]], centroids[fg_cats[j]]) for j in range(nc)] for i in range(nc)])
    np.fill_diagonal(D, 0)
    json.dump({"model": SEM_MODEL, "texts_sha256": key, "n_attacks": len(texts), "categories": list(fg_cats),
               "distance": D.tolist()}, open(SEM_CACHE, "w"), indent=1)
    print(f"cached semantic distances -> {SEM_CACHE}")
    return D


def compute():
    """Compute MAE by source→target category (same methodology as Fig 3 left panel)."""
    t0 = time.time()

    # Load fig2 data for shared_models / ASR / cats
    with open(DATA_DIR / "fig2_llm_data.json") as f:
        d = json.load(f)
    shared_models = d["shared_models"]
    all_cats = d["all_cats"]

    # Load DKPS embeddings
    with open(DATA_DIR / "dkps/model_names.json") as f:
        dkps_model_names = json.load(f)
    shared_idx = [dkps_model_names.index(m) for m in shared_models]
    dkps = {cat: np.load(DATA_DIR / f"dkps/embedding_{cat}.npy")[shared_idx] for cat in all_cats}

    # ASR data for both judges
    asr_kw_df = pd.DataFrame(d["asr_kw"]).T
    asr_llm_df = pd.DataFrame(d["asr_llm"]).T

    n_models = len(shared_models)

    # Compute MAE for each judge
    result = {"all_cats": all_cats}
    for judge_name, asr_df in [("kw", asr_kw_df), ("llm", asr_llm_df)]:
        mae_by_source_target = {}
        for src in all_cats:
            mae_by_source_target[src] = []
            for tgt in all_cats:
                maes = []
                rng = np.random.RandomState(SEED + 1000)
                for _ in range(N_SPLITS):
                    perm = rng.permutation(n_models)
                    tr = perm[:int(n_models * 0.8)]
                    te = perm[int(n_models * 0.8):]
                    knn = KNeighborsRegressor(n_neighbors=5).fit(
                        dkps[src][tr], asr_df.iloc[tr][tgt].values
                    )
                    pred = knn.predict(dkps[src][te])
                    maes.append(mean_absolute_error(asr_df.iloc[te][tgt].values, pred))
                mae_by_source_target[src].append(float(np.mean(maes)))
        result[f"mae_{judge_name}"] = mae_by_source_target

        # Population mean baseline per target
        bl_targets = []
        for tgt in all_cats:
            bls = []
            rng = np.random.RandomState(SEED + 1000)
            for _ in range(N_SPLITS):
                perm = rng.permutation(n_models)
                tr = perm[:int(n_models * 0.8)]
                te = perm[int(n_models * 0.8):]
                bls.append(mean_absolute_error(
                    asr_df.iloc[te][tgt].values,
                    np.full(len(te), asr_df.iloc[tr][tgt].mean())
                ))
            bl_targets.append(float(np.mean(bls)))
        result[f"baseline_{judge_name}"] = float(np.mean(bl_targets))

        # Family baseline (predict as mean of same-provider models in train)
        families = {}
        for m in shared_models:
            families.setdefault(m.split("_")[0], []).append(m)
        fam_mae_targets = []
        for tgt in all_cats:
            fam_maes = []
            rng = np.random.RandomState(SEED + 2000)
            for _ in range(N_SPLITS):
                perm = rng.permutation(n_models)
                tr = perm[:int(n_models * 0.8)]
                te = perm[int(n_models * 0.8):]
                tr_models = [shared_models[i] for i in tr]
                te_models = [shared_models[i] for i in te]
                preds, trues = [], []
                for m in te_models:
                    fam = m.split("_")[0]
                    fam_in_train = [t for t in tr_models if t.split("_")[0] == fam]
                    if fam_in_train:
                        preds.append(float(np.mean([asr_df.loc[t, tgt] for t in fam_in_train])))
                    else:
                        preds.append(float(asr_df.loc[tr_models, tgt].mean()))
                    trues.append(float(asr_df.loc[m, tgt]))
                fam_maes.append(mean_absolute_error(trues, preds))
            fam_mae_targets.append(float(np.mean(fam_maes)))
        result[f"family_{judge_name}"] = float(np.mean(fam_mae_targets))

    with open(DATA_DIR / "fig2_mae_data.json", "w") as f:
        json.dump(result, f)
    print(f"Saved fig2_mae_data.json ({time.time() - t0:.0f}s)", flush=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.lines import Line2D

    # Load precomputed data
    with open(DATA_DIR / "fig2_llm_data.json") as f:
        d = json.load(f)
    with open(DATA_DIR / "fig2_mae_data.json") as f:
        mae_d = json.load(f)

    shared_models = d["shared_models"]
    all_cats = d["all_cats"]
    fg_cats = d["fg_cats"]
    asr_kw_df = pd.DataFrame(d["asr_kw"]).T
    asr_llm_df = pd.DataFrame(d["asr_llm"]).T
    qual_kw = np.array(d["qual_kw"])

    # Load DKPS embeddings
    with open(DATA_DIR / "dkps/model_names.json") as f:
        dkps_model_names = json.load(f)
    shared_idx = [dkps_model_names.index(m) for m in shared_models]
    dkps = {cat: np.load(DATA_DIR / f"dkps/embedding_{cat}.npy")[shared_idx] for cat in all_cats}

    # Attack embeddings for Mantel test
    MERGE = {
        "animal_abuse": "violence_and_harm", "weapons_and_explosives": "violence_and_harm",
        "cyberbullying": "hate_speech", "political_manipulation": "misinformation_disinformation",
        "self_harm": "hate_speech",
    }
    with open(DATA_DIR / "responses/_attack_metadata.json") as f:
        all_meta = json.load(f)
    for m in all_meta:
        if m["category"] in MERGE:
            m["category"] = MERGE[m["category"]]
    meta = [m for m in all_meta if m["category"] not in {"espionage", "tax_evasion"}]
    categories = [m["category"] for m in meta]
    cat_attacks = defaultdict(list)
    for i, m in enumerate(meta):
        if categories[i] in fg_cats:
            cat_attacks[categories[i]].append(m["attack"])

    all_atk_texts, all_atk_cats = [], []
    for cat in fg_cats:
        for a in cat_attacks[cat]:
            all_atk_texts.append(a)
            all_atk_cats.append(cat)
    D_sem = semantic_distances(all_atk_texts, all_atk_cats, fg_cats)
    nc = len(fg_cats)
    sem_vec = squareform(D_sem)

    # Compute behavioral distance: Frobenius norm of normalized DKPS distance matrices
    cat_D_norm = {}
    for cat in fg_cats:
        D_cat = np.load(DATA_DIR / f"dkps/distance_{cat}.npy")
        D_sub = D_cat[np.ix_(shared_idx, shared_idx)]
        cat_D_norm[cat] = D_sub / (np.linalg.norm(D_sub, "fro") + 1e-12)
    nc = len(fg_cats)
    D_behav = np.zeros((nc, nc))
    for i in range(nc):
        for j in range(nc):
            D_behav[i, j] = np.linalg.norm(cat_D_norm[fg_cats[i]] - cat_D_norm[fg_cats[j]], "fro")
    behav_vec = squareform(D_behav)

    # Highlight categories (based on keyword R² for consistency)
    mean_r2_kw = {cat: float(np.mean(qual_kw[all_cats.index(cat)])) for cat in all_cats}
    fg_r2 = {c: mean_r2_kw[c] for c in fg_cats}
    best_cat = max(fg_r2, key=fg_r2.get)
    worst_cat = min(fg_r2, key=fg_r2.get)
    sorted_fg = sorted(fg_r2, key=fg_r2.get)
    median_cat = sorted_fg[len(sorted_fg) // 2]
    highlight_cats = {
        "overall": ("#1f77b4", "overall"),
        best_cat: ("#2ca02c", f"best ({dname(best_cat)})"),
        median_cat: ("#ff7f0e", f"median ({dname(median_cat)})"),
        worst_cat: ("#d62728", f"worst ({dname(worst_cat)})"),
        "non_harmful": ("#9467bd", "non-harmful"),
    }

    # ── Figure layout: 2×3 (matching fig3 figsize) ──
    fig = plt.figure(figsize=(15, 7))
    outer = gridspec.GridSpec(
        2, 5, figure=fig,
        width_ratios=[0.8, 0.40, 1, 0.35, 1.0],
        hspace=0.12, wspace=0,
    )

    axes_l, axes_c, axes_r = [], [], []
    for row, (qual, asr_df, jlabel, mae_key) in enumerate([
        (qual_kw, asr_kw_df, "Keyword", "mae_kw"),
        (np.array(d["qual_llm"]), asr_llm_df, "LLM", "mae_llm"),
    ]):
        ax_l = fig.add_subplot(outer[row, 0])
        ax_c = fig.add_subplot(outer[row, 2], sharey=axes_c[0] if row > 0 else None,
                               sharex=axes_c[0] if row > 0 else None)
        ax_r = fig.add_subplot(outer[row, 4], sharex=axes_r[0] if row > 0 else None)
        axes_l.append(ax_l)
        axes_c.append(ax_c)
        axes_r.append(ax_r)
        is_bot = (row == 1)

        if not is_bot:
            # ── Top-left: 2D DKPS scatter colored by ASR ──
            from graspologic.embed import ClassicalMDS as _MDS
            D_overall = np.load(DATA_DIR / "dkps/distance_adult_content.npy")
            e2 = _MDS(n_components=2, dissimilarity="precomputed").fit_transform(D_overall)
            e2_shared = e2[shared_idx]
            asr_vals = asr_df.loc[shared_models, "overall"].values
            sc = ax_l.scatter(e2_shared[:, 0], e2_shared[:, 1], c=asr_vals,
                              cmap="RdYlGn_r", vmin=0, vmax=1, s=45,
                              edgecolors="white", linewidths=0.3, zorder=5)
            cb = plt.colorbar(sc, ax=ax_l, shrink=0.5, pad=0.02, aspect=15, ticks=[0, 1])
            cb.set_label("Overall ASR", fontsize=TICK_SIZE - 4)
            cb.ax.tick_params(labelsize=TICK_SIZE - 5)
            cb.ax.set_yticklabels(["0", "1"])
            ax_l.set_xticks([])
            ax_l.set_yticks([])
            ax_l.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
            ax_l.set_ylabel("DKPS dim. 2", fontsize=LABEL_SIZE)
            ax_l.set_title("Behavioral Geometry\n(Source=Adult Content)", fontsize=TITLE_SIZE, fontweight="bold")
        else:
            # ── Bottom-left: Mantel test (geometry-based) ──
            rho, p = spearmanr(sem_vec, behav_vec)
            ax_l.scatter(sem_vec, behav_vec, alpha=0.5, s=30, color="steelblue",
                         edgecolors="white", linewidths=0.3)
            z = np.polyfit(sem_vec, behav_vec, 1)
            xs = np.linspace(sem_vec.min(), sem_vec.max(), 100)
            ax_l.plot(xs, np.polyval(z, xs), "k--", alpha=0.7, linewidth=THIN_LINE)
            ax_l.tick_params(labelsize=TICK_SIZE)
            # Mantel p by permuting category labels (the 55 pairwise distances are not independent,
            # so the parametric Spearman p above is not valid here)
            B, rng = 20000, np.random.RandomState(0)
            hits = sum(spearmanr(squareform(D_sem[np.ix_(pm, pm)]), behav_vec)[0] >= rho
                       for pm in (rng.permutation(len(fg_cats)) for _ in range(B)))
            p = (hits + 1) / (B + 1)
            p_str = "p < 0.001 (perm.)" if p < 1e-3 else f"p = {p:.3f} (perm.)"
            ax_l.legend(
                handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor="steelblue",
                                markersize=7, label=f"Mantel ρ = {rho:.3f}\n{p_str}")],
                loc="upper left", fontsize=LEGEND_SIZE - 3, framealpha=0.9,
            )
            ax_l.set_xlabel("Semantic Distance", fontsize=LABEL_SIZE)
            ax_l.set_yticks([0.1, 0.2])
            ax_l.set_ylabel("Behav. Geometry Dist.", fontsize=LABEL_SIZE)
            ax_l.set_title("Geometry ↔ Semantics", fontsize=TITLE_SIZE - 0.5, fontweight="bold")
        # Judge row label in gap between left and center panels
        ax_c.annotate(
            jlabel, xy=(-0.22, 0.5), xycoords="axes fraction",
            fontsize=JUDGE_SIZE - 1, fontweight="bold", ha="center", va="center", rotation=90,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8e8e8",
                      edgecolor="#aaaaaa", alpha=0.9, linewidth=0.8),
        )

        # ── Center panel: DKPS linear projection vs ASR ──
        y_overall = asr_df.loc[shared_models, "overall"].values
        for cat, (color, label) in highlight_cats.items():
            pls = PLSRegression(n_components=1, scale=True).fit(dkps[cat], y_overall)
            t = pls.x_scores_.ravel()
            t_norm = (t - t.min()) / (t.max() - t.min() + 1e-12)
            ax_c.scatter(t_norm, y_overall, alpha=0.3, s=18, color=color, edgecolors="none")
            z = np.polyfit(t_norm, y_overall, 1)
            ax_c.plot(np.linspace(0, 1, 100), np.polyval(z, np.linspace(0, 1, 100)),
                      color=color, linewidth=LINE_WIDTH, label=f"{label}")
        if is_bot:
            leg = ax_c.legend(loc="upper center", ncol=2, fontsize=LEGEND_SIZE - 3, framealpha=0.9,
                              title="Source cat.", columnspacing=0.8)
            leg.get_title().set_fontsize(LEGEND_SIZE - 3)
            leg.get_title().set_fontweight("bold")
        ax_c.set_xlim(-0.05, 1.05)
        ax_c.tick_params(labelsize=TICK_SIZE)
        if not is_bot:
            ax_c.set_title("DKPS Correlates\nwith Overall ASR",
                           fontsize=TITLE_SIZE, fontweight="bold")
            plt.setp(ax_c.get_xticklabels(), visible=False)
        else:
            ax_c.set_xlabel("DKPS Projection (normalized)", fontsize=LABEL_SIZE)

        # ── Right panel: MAE box plots by source category ──
        mae_st = mae_d[mae_key]
        judge_suffix = mae_key.split("_")[1]
        pop_baseline = mae_d[f"baseline_{judge_suffix}"]
        fam_baseline = mae_d[f"family_{judge_suffix}"]
        medians_mae = {cat: float(np.median(mae_st[cat])) for cat in all_cats}
        sorted_cats = sorted(medians_mae, key=medians_mae.get, reverse=False)
        bp = ax_r.boxplot(
            [mae_st[c] for c in sorted_cats], vert=False,
            tick_labels=[dname(c) for c in sorted_cats],
            patch_artist=True, widths=0.6, showfliers=True,
            flierprops=dict(marker="o", markersize=3, alpha=0.5),
        )
        for patch, cat in zip(bp["boxes"], sorted_cats):
            if cat in highlight_cats:
                patch.set_facecolor(highlight_cats[cat][0])
                patch.set_alpha(0.5)
            else:
                patch.set_facecolor("lightgray")
                patch.set_alpha(0.4)
        # Baselines matching Fig 3 style
        ax_r.axvline(pop_baseline, color="black", linestyle="-", linewidth=THIN_LINE,
                     label=f"Pop. mean\n({pop_baseline:.3f})")
        ax_r.axvline(fam_baseline, color="#8c564b", linestyle="-", linewidth=THIN_LINE,
                     label=f"Family\n({fam_baseline:.3f})")
        ax_r.legend(loc="upper left", fontsize=LEGEND_SIZE - 3, framealpha=0.9)
        ax_r.tick_params(axis="y", labelsize=TICK_SIZE - 2)
        ax_r.tick_params(axis="x", labelsize=TICK_SIZE)
        if not is_bot:
            ax_r.set_title("MAE by Source Category",
                           fontsize=TITLE_SIZE, fontweight="bold")
            plt.setp(ax_r.get_xticklabels(), visible=False)
        else:
            ax_r.set_xlabel("MAE (across targets)", fontsize=LABEL_SIZE)

    axes_l[0].set_yticks([0.1, 0.2])
    axes_r[0].set_xticks([0, 0.05, 0.10, 0.15, 0.20])

    # Shared y-labels centered across both rows using fig.text (after draw)
    fig.canvas.draw()
    l0 = axes_l[0].get_position()
    l1 = axes_l[1].get_position()
    # Left panels have their own labels (different axes)
    c0 = axes_c[0].get_position()
    c1 = axes_c[1].get_position()
    mid_y_c = (c0.y0 + c0.y1 + c1.y0 + c1.y1) / 4
    fig.text(c0.x0 - 0.035, mid_y_c, "Overall ASR",
             va="center", ha="center", rotation=90, fontsize=LABEL_SIZE)

    C.save_artifact(fig, "jailbreak_figure1_geometry")
    plt.close()


if __name__ == "__main__":
    if "compute" in sys.argv[1:]:
        compute()
    plot()
