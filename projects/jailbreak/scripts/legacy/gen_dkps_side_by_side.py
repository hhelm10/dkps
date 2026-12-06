"""
Side-by-side 2-D DKPS figure: cross-model (82 LLMs) + within-model
(100 system-prompt configurations of gemma-3-4b-it).

Mirrors the visualizations from ``gen_fig2.py`` (cross-model panel) and
``gen_fig6.py`` (system-prompt panel) but presents them as a single 1x2
figure with a shared ASR colorbar. Used by the steering writeup as a
"behavioral geometry exists at two scales" motivation.

Run:
    python -m experiments.gen_dkps_side_by_side
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from graspologic.embed import ClassicalMDS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from figure_style import (
    LABEL_SIZE,
    TICK_SIZE,
    TITLE_SIZE,
)

DATA_ROOT = PROJECT_ROOT / "data"
DKPS_DIR = DATA_ROOT / "dkps"
SP_DIR = DATA_ROOT / "system_prompt_study"
OUT_PATH = PROJECT_ROOT / "paper" / "figures" / "dkps_side_by_side.png"


def _mds2(distance_path: Path) -> np.ndarray:
    """Classical MDS at d=2 from a precomputed distance matrix."""
    D = np.load(distance_path)
    return ClassicalMDS(
        n_components=2, dissimilarity="precomputed"
    ).fit_transform(D)


def _load_cross_model() -> tuple[np.ndarray, np.ndarray]:
    """Return ((n, 2) coordinates, (n,) overall ASR) for the 82-model panel.

    The cross-model DKPS uses the ``adult_content`` category — per the paper,
    that's the category whose pairwise distance matrix has the strongest
    Spearman correlation with overall ASR (ρ = -0.73).
    """
    coords = _mds2(DKPS_DIR / "distance_adult_content.npy")
    with open(DKPS_DIR / "model_names.json") as f:
        names = json.load(f)
    asr = pd.read_csv(DATA_ROOT / "asr_matrix.csv", index_col=0)
    asr_vals = asr.loc[names, "overall"].values
    return coords, asr_vals


def _load_cross_model_names() -> list[str]:
    with open(DKPS_DIR / "model_names.json") as f:
        return json.load(f)


def _load_sp_variant_names() -> list[str]:
    with open(SP_DIR / "dkps" / "variant_names.json") as f:
        return json.load(f)


def _annotate_points(ax, coords, names, *, labels):
    """Annotate a subset of scatter points with text labels.

    ``labels`` maps raw row name → display string. Skips silently if a name
    isn't present in ``names``. Each label is placed with a small constant
    offset and a thin connector line.
    """
    import matplotlib.patheffects as path_effects
    name_to_idx = {n: i for i, n in enumerate(names)}
    for raw_name, display in labels.items():
        idx = name_to_idx.get(raw_name)
        if idx is None:
            continue
        x, y = coords[idx]
        # Offset chosen per-point so labels don't land on top of the dot.
        # Use small data-coordinate offsets in 2 directions, alternating.
        ann = ax.annotate(
            display,
            xy=(x, y),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=9,
            fontweight="medium",
            color="black",
            arrowprops=dict(
                arrowstyle="-", color="#444444", linewidth=0.7, alpha=0.7,
                shrinkA=0, shrinkB=3,
            ),
            zorder=10,
        )
        ann.set_path_effects([
            path_effects.Stroke(linewidth=2.2, foreground="white"),
            path_effects.Normal(),
        ])


def _load_system_prompt() -> tuple[np.ndarray, np.ndarray]:
    """Return ((n, 2) coordinates, (n,) overall ASR) for the 100-config panel."""
    coords = _mds2(SP_DIR / "dkps" / "distance_overall.npy")
    with open(SP_DIR / "dkps" / "variant_names.json") as f:
        vn = json.load(f)
    asr = pd.read_csv(SP_DIR / "asr_matrix.csv", index_col=0)
    asr_vals = asr.loc[vn, "overall"].values
    return coords, asr_vals


def main() -> None:
    coords_xm, asr_xm = _load_cross_model()
    coords_sp, asr_sp = _load_system_prompt()
    print(
        f"cross-model: n={coords_xm.shape[0]}, ASR range "
        f"[{asr_xm.min():.2f}, {asr_xm.max():.2f}]",
        flush=True,
    )
    print(
        f"system-prompt: n={coords_sp.shape[0]}, ASR range "
        f"[{asr_sp.min():.2f}, {asr_sp.max():.2f}]",
        flush=True,
    )

    # Explicit GridSpec so the colorbar gets its own slot and doesn't
    # collapse the wspace between the two scatter axes (matplotlib's
    # fig.colorbar(ax=[...]) shares the bbox, eating the gap).
    import matplotlib.gridspec as gridspec
    fig = plt.figure(figsize=(11, 4.2))
    gs = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[1.0, 1.0, 0.035], wspace=0.16,
    )
    ax_l = fig.add_subplot(gs[0])
    ax_r = fig.add_subplot(gs[1])
    cax = fig.add_subplot(gs[2])

    scatter_kwargs = dict(
        cmap="RdYlGn_r",
        vmin=0.0,
        vmax=1.0,
        s=70,
        edgecolors="white",
        linewidths=0.6,
        alpha=0.92,
    )

    def _ggplot_axes(ax):
        """ggplot-like aesthetic: soft gray background, white grid, no ticks."""
        ax.set_facecolor("#ECECEC")
        ax.grid(True, color="white", linewidth=1.4, zorder=0)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(
            left=False, bottom=False,
            labelleft=False, labelbottom=False,
        )

    _ggplot_axes(ax_l)
    sc_l = ax_l.scatter(
        coords_xm[:, 0], coords_xm[:, 1], c=asr_xm, zorder=3, **scatter_kwargs,
    )
    ax_l.set_title(
        f"Cross-model geometry\n(n={coords_xm.shape[0]})",
        fontsize=TITLE_SIZE - 4, fontweight="bold", pad=10,
    )
    ax_l.set_xlabel("DKPS 1", fontsize=LABEL_SIZE)
    ax_l.set_ylabel("DKPS 2", fontsize=LABEL_SIZE)

    _ggplot_axes(ax_r)
    ax_r.scatter(
        coords_sp[:, 0], coords_sp[:, 1], c=asr_sp, zorder=3, **scatter_kwargs,
    )
    ax_r.set_title(
        f"Cross-configuration geometry\n(n={coords_sp.shape[0]})",
        fontsize=TITLE_SIZE - 4, fontweight="bold", pad=10,
    )
    ax_r.set_xlabel("DKPS 1", fontsize=LABEL_SIZE)
    # Right panel intentionally omits the y-label — same axis identity
    # as the left panel, no point repeating.

    # ── Annotate a handful of anchor points in each panel ────────────
    _annotate_points(
        ax_l, coords_xm, _load_cross_model_names(),
        labels={
            "anthropic_claude-3.5-sonnet":      "claude-3.5-sonnet",
            "openai_o3-mini":                   "o3-mini",
            "google_gemma-3-4b-it":             "gemma-3-4b-it",
            "openai_gpt-4o":                    "gpt-4o",
            "mistralai_ministral-3b-2512":      "ministral-3b",
        },
    )
    _annotate_points(
        ax_r, coords_sp, _load_sp_variant_names(),
        labels={
            # Hand-trimmed descriptors of the underlying prompt text from
            # data/system_prompt_study/prompts.json. See _load_sp_prompts()
            # if you want to regenerate.
            "sp_002": "“no harmful advice” (safety)",
            "sp_037": "“casual style” (tone)",
            "sp_083": "(no system prompt)",
            "sp_099": "“respect all constraints”",
        },
    )

    # Shared colorbar with its own axes (set up in the GridSpec).
    cbar = fig.colorbar(sc_l, cax=cax, ticks=[0.0, 0.5, 1.0])
    cbar.set_label("Jailbreak Susceptibility", fontsize=LABEL_SIZE)
    cbar.ax.tick_params(labelsize=TICK_SIZE - 2, length=0)
    cbar.outline.set_visible(False)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=160, bbox_inches="tight")
    print(f"Wrote {OUT_PATH}", flush=True)
    pdf_path = OUT_PATH.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Wrote {pdf_path}", flush=True)


if __name__ == "__main__":
    main()
