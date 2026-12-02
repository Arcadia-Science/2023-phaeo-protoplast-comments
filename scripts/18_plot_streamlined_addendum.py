"""Generate streamlined, publication-grade Arcadia addendum figures in figures/addendum/.

Replaces the redundant or non-Arcadia experimental plots previously used in the
protoplast addendum with four cohesive, deterministic, house-style figures:

  1. figures/addendum/fig_addendum_growth.{png,svg}
  2. figures/addendum/fig_addendum_alcalase.{png,svg}
  3. figures/addendum/fig_addendum_drugs.{png,svg}
  4. figures/addendum/fig_addendum_drug_heatmap.{png,svg}

Run with Python 3.11+ (`arcadia-pycolor==0.7.2`):

    python3 scripts/18_plot_streamlined_addendum.py
"""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["SOURCE_DATE_EPOCH"] = "1794355200"

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image, ImageFont
from scipy import stats

import arcadia_pycolor as apc

OUT_DIR = ROOT / "figures" / "addendum"
PRISM_CSV = ROOT / "data" / "prism_extracted" / "prism_values.csv"
GROWTH_CSV = ROOT / "results" / "growth_od730_doubling_times.csv"
FIELD_SUMMARY_CSV = ROOT / "results" / "cellpose_field_summary.csv"
MANUAL_ALCALASE_CSV = ROOT / "results" / "manual_alcalase_protoplast.csv"
MORPHOTYPE_FIELDS_CSV = ROOT / "results" / "cellpose_morphotype_fields.csv"
_CELL_CSV = ROOT / "results" / "cellpose_cell_features.csv"
_CELL_CSV_GZ = ROOT / "results" / "cellpose_cell_features.csv.gz"
CELL_FEATURES_CSV = _CELL_CSV if _CELL_CSV.exists() else _CELL_CSV_GZ

FONT_DIR = Path(os.environ.get("PHAEO_FONT_DIR", Path.home() / "Library" / "Fonts"))
SANS_FONT = FONT_DIR / "AtkinsonHyperlegibleNext-Regular.ttf"

MU = "\u03bc"
MICRO_BAD = "\u00b5"
NBSP = "\u00a0"
MINUS = "\u2212"
ENDASH = "\u2013"
PLUSMINUS = "\u00b1"

ALCALASE_DOSES = ["0", "0.3", "0.6", "1.0", "1.5"]

DRUG_ORDER = [
    "1% DMSO",
    "2.5% DMSO",
    f"10 {MU}M Lat B",
    f"25 {MU}M Lat B",
    f"100 {MU}M blebbistatin",
    f"250 {MU}M blebbistatin",
    f"100 {MU}M CK-666",
    f"250 {MU}M CK-666",
    f"100 {MU}M CK-689",
    f"250 {MU}M CK-689",
    f"100 {MU}M SMIFH2",
    f"250 {MU}M SMIFH2",
    f"1 {MU}M jasplakinolide",
    f"5 {MU}M jasplakinolide",
    f"10 {MU}M jasplakinolide",
]

# Dose ticks paired with compound group headers below
DRUG_DOSE_TICKS = [
    "1%",
    "2.5%",
    f"10{NBSP}{MU}M",
    f"25{NBSP}{MU}M",
    f"100{NBSP}{MU}M",
    f"250{NBSP}{MU}M",
    f"100{NBSP}{MU}M",
    f"250{NBSP}{MU}M",
    f"100{NBSP}{MU}M",
    f"250{NBSP}{MU}M",
    f"100{NBSP}{MU}M",
    f"250{NBSP}{MU}M",
    f"1{NBSP}{MU}M",
    f"5{NBSP}{MU}M",
    f"10{NBSP}{MU}M",
]

DRUG_GROUPS = [
    ("DMSO", 0, 1),
    ("Lat B", 2, 3),
    (f"({MINUS})-Blebbistatin", 4, 5),
    ("CK-666", 6, 7),
    ("CK-689", 8, 9),
    ("SMIFH2", 10, 11),
    ("Jasplakinolide", 12, 14),
]

TRIALS = ["6_9", "6_15"]
TRIAL_LABELS = {
    "6_9": "Trial 1 (6/9/22)",
    "6_15": "Trial 2 (6/15/22)",
}
TRIAL_COLORS = {
    "6_9": str(apc.aegean),
    "6_15": str(apc.seaweed),
}

PCA_FEATURES = (
    "aspect_ratio",
    "circularity",
    "solidity",
    "eccentricity",
    "extent",
    "area_um2",
    "major_axis_um",
    "minor_axis_um",
    "perimeter_um",
    "equivalent_diameter_um",
    "feret_diameter_max_um",
    "intensity_mean",
    "intensity_sd",
    "intensity_min",
    "intensity_max",
    "mean_cellprob",
    "max_cellprob",
    "moments_hu-0",
    "moments_hu-1",
    "moments_hu-2",
    "moments_hu-3",
    "moments_hu-4",
    "moments_hu-5",
    "moments_hu-6",
    "inertia_tensor_eigvals-0",
    "inertia_tensor_eigvals-1",
)


def _setup_arcadia(hash_salt: str) -> None:
    apc.mpl.setup(font_dirpath=str(FONT_DIR) if FONT_DIR.exists() else None)
    plt.rcParams["svg.hashsalt"] = hash_salt


def _save_untemplated(fig: plt.Figure, png_path: Path) -> tuple[int, int]:
    """Save untemplated 300-dpi PNG flattened onto white + Illustrator-fixed SVG."""
    png_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path = png_path.with_suffix(".svg")
    fig.savefig(png_path, **apc.mpl.SAVEFIG_KWARGS_PRINT)
    fig.savefig(svg_path, **apc.mpl.SAVEFIG_KWARGS_PRINT)
    apc.mpl._fix_svg_fonts_for_illustrator(str(svg_path))
    plt.close(fig)

    image = Image.open(png_path).convert("RGBA")
    flat = Image.new("RGB", image.size, (255, 255, 255))
    flat.paste(image, mask=image.split()[-1])
    flat.save(png_path, dpi=(300, 300))

    svg_text = svg_path.read_text(encoding="utf-8")
    if MICRO_BAD in svg_text:
        raise SystemExit(f"{svg_path.name} contains U+00B5 micro sign; use U+03BC Greek mu")
    return flat.size


def _panel_title(ax: plt.Axes, letter: str, subtitle: str, pad: float = 10) -> None:
    size = plt.rcParams["figure.titlesize"] * 0.85
    ax.set_title(
        f"{letter}   {subtitle}",
        loc="left",
        fontsize=size,
        fontweight="bold",
        color=str(apc.charcoal),
        pad=pad,
    )


# ---------------------------------------------------------------------------
# Figure 1: OD730 growth curves & fitted doubling times
# ---------------------------------------------------------------------------
def plot_fig_growth() -> tuple[Path, tuple[int, int], dict]:
    _setup_arcadia("phaeo-addendum-growth")
    prism = pd.read_csv(PRISM_CSV)
    growth = prism[
        (prism["source_file"] == "AtanasGrowthCurve.pzfx")
        & (prism["table"] == "OD730")
        & (prism["column"].str.contains("#"))
    ].copy()
    growth["hours"] = pd.to_numeric(growth["x_value"])
    growth["od"] = pd.to_numeric(growth["value"])
    growth["strain"] = growth["column"].str.replace(r" #.*", "", regex=True).replace(
        {"646": "UTEX646", "2560": "CCMP2560"}
    )

    doubling = pd.read_csv(GROWTH_CSV)
    # Verify exact regression match against 03_growth_curves.py
    fit_start, fit_end = 22, 132
    for _, row in doubling.iterrows():
        sub = growth[(growth["column"] == row["well"]) & (growth["hours"] >= fit_start) & (growth["hours"] <= fit_end)]
        reg = stats.linregress(sub["hours"], sub["od"].map(math.log))
        dt = math.log(2) / reg.slope
        assert abs(dt - float(row["doubling_time_h"])) < 1e-6

    width, row_h = apc.mpl.get_figure_dimensions("full_wide")
    fig = plt.figure(figsize=(width, row_h * 1.05))
    # Fixed deterministic axes in figure coordinates
    ax_a = fig.add_axes((0.075, 0.16, 0.515, 0.71))
    ax_b = fig.add_axes((0.680, 0.16, 0.295, 0.71))

    strain_meta = [
        ("CCMP2560", f"CCMP{NBSP}2560", str(apc.aegean)),
        ("UTEX646", f"UTEX{NBSP}646", str(apc.amber)),
    ]

    # Panel A: OD730 trajectories (log scale makes exponential window visibly linear)
    ax_a.axvspan(fit_start, fit_end, color=str(apc.chateau), alpha=0.18, linewidth=0, zorder=0)
    ax_a.axvline(fit_start, color=str(apc.chateau), linestyle=":", linewidth=1.0, zorder=1)
    ax_a.axvline(fit_end, color=str(apc.chateau), linestyle=":", linewidth=1.0, zorder=1)
    ax_a.text(
        0.5 * (fit_start + fit_end),
        0.92,
        f"Exponential fit window ({fit_start}{ENDASH}{fit_end}{NBSP}h)",
        ha="center",
        va="top",
        fontsize=12.5,
        color=str(apc.charcoal),
        zorder=2,
    )

    for code, display, color in strain_meta:
        part = growth[growth["strain"] == code]
        for _, well_df in part.groupby("column", sort=True):
            well_df = well_df.sort_values("hours")
            ax_a.plot(
                well_df["hours"],
                well_df["od"],
                color=color,
                alpha=0.32,
                linewidth=1.1,
                zorder=2,
            )
        mean_df = part.groupby("hours", as_index=False)["od"].mean().sort_values("hours")
        ax_a.plot(
            mean_df["hours"],
            mean_df["od"],
            color=color,
            marker="o",
            markersize=5.5,
            linewidth=2.6,
            label=display,
            zorder=4,
        )
        last_h = float(mean_df["hours"].iloc[-1])
        last_od = float(mean_df["od"].iloc[-1])
        ax_a.text(
            last_h + 3.5,
            last_od,
            display,
            color=color,
            fontsize=13.5,
            fontweight="bold",
            va="center",
            ha="left",
        )

    ax_a.set_yscale("log")
    ax_a.set_xlim(-4, 232)
    ax_a.set_ylim(0.085, 1.05)
    yticks = [0.1, 0.2, 0.4, 0.8]
    ax_a.set_yticks(yticks)
    ax_a.set_yticklabels(["0.1", "0.2", "0.4", "0.8"])
    ax_a.minorticks_off()
    ax_a.set_xticks([0, 40, 80, 120, 160, 200])
    ax_a.set_xlabel(f"Time ({NBSP}h)".replace(f"({NBSP}", "("))
    ax_a.set_ylabel("Optical density (OD730)")
    _panel_title(ax_a, "A", f"Log-scale OD730 growth trajectories ({fit_start}{ENDASH}{fit_end}{NBSP}h fit)")
    apc.mpl.style_plot(ax_a, monospaced_axes="both")

    # Legend for well vs mean in Panel A lower right
    legend_handles = [
        Line2D([0], [0], color=str(apc.charcoal), alpha=0.4, linewidth=1.2, label="Individual well (n = 5)"),
        Line2D([0], [0], color=str(apc.charcoal), marker="o", markersize=5.5, linewidth=2.6, label="Strain mean"),
    ]
    ax_a.legend(handles=legend_handles, frameon=False, loc="lower right", fontsize=12)

    # Panel B: Doubling time comparison
    ax_b.axhline(100.0, color=str(apc.charcoal), linestyle="--", linewidth=1.2, alpha=0.75, zorder=1)
    ax_b.text(
        -0.42,
        103.0,
        f"2023 text estimate (~100{NBSP}h)",
        ha="left",
        va="bottom",
        fontsize=12.0,
        color=str(apc.charcoal),
        zorder=2,
    )

    summary_stats = {}
    offsets = np.linspace(-0.13, 0.13, 5)
    for idx, (code, display, color) in enumerate(strain_meta):
        vals = doubling.loc[doubling["strain"] == code].sort_values("well")["doubling_time_h"].to_numpy(dtype=float)
        mean_val = float(vals.mean())
        sd_val = float(vals.std(ddof=1))
        summary_stats[code] = (mean_val, sd_val)

        ax_b.bar(
            [idx],
            [mean_val],
            width=0.46,
            color=color,
            alpha=0.26,
            edgecolor=color,
            linewidth=1.4,
            zorder=2,
        )
        ax_b.errorbar(
            [idx],
            [mean_val],
            yerr=[sd_val],
            fmt="none",
            ecolor=str(apc.charcoal),
            elinewidth=1.6,
            capsize=5,
            capthick=1.6,
            zorder=4,
        )
        ax_b.scatter(
            np.full(len(vals), idx) + offsets,
            vals,
            s=44,
            color=color,
            edgecolors=str(apc.charcoal),
            linewidths=0.8,
            zorder=5,
        )
        label_y = mean_val + sd_val + (8.0 if idx == 0 else 6.0)
        if idx == 1:
            label_y = float(vals.max()) + 4.5
        else:
            label_y = float(vals.max()) + 4.5
        ax_b.text(
            idx,
            label_y,
            f"{mean_val:.1f}{NBSP}{PLUSMINUS}{NBSP}{sd_val:.1f}{NBSP}h",
            ha="center",
            va="bottom",
            fontsize=12.5,
            fontfamily="Atkinson Hyperlegible Mono",
            color=str(apc.charcoal),
        )

    ax_b.set_xlim(-0.52, 1.52)
    ax_b.set_ylim(0, 162)
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels([f"CCMP{NBSP}2560", f"UTEX{NBSP}646"])
    ax_b.set_ylabel("Fitted doubling time (h)")
    _panel_title(ax_b, "B", "Exponential doubling time")
    apc.mpl.style_plot(ax_b, monospaced_axes="y", categorical_axes="x")

    out_png = OUT_DIR / "fig_addendum_growth.png"
    dims = _save_untemplated(fig, out_png)
    return out_png, dims, summary_stats


# ---------------------------------------------------------------------------
# Figure 2: Cohesive 3-panel Alcalase figure (Protoplast %, Morphotypes, PCA)
# ---------------------------------------------------------------------------
def _compute_alcalase_pca(alc_cells: pd.DataFrame):
    present = []
    for feat in PCA_FEATURES:
        if feat not in alc_cells.columns:
            continue
        vals = pd.to_numeric(alc_cells[feat], errors="coerce").to_numpy(dtype=float)
        if len(vals) and np.isfinite(vals).all():
            present.append(feat)
    matrix = alc_cells[present].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    varying = matrix.std(axis=0) > 1e-8
    present_kept = [feat for feat, keep in zip(present, varying) if keep]
    matrix = matrix[:, varying]
    matrix = (matrix - matrix.mean(axis=0)) / matrix.std(axis=0)
    _u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    # Fix component signs deterministically across BLAS/LAPACK backends so
    # Panel C orientation and label anchors match across macOS and Linux.
    if "circularity" in present_kept and vt[0, present_kept.index("circularity")] < 0:
        vt[0] *= -1.0
    if vt[1, int(np.argmax(np.abs(vt[1])))] < 0:
        vt[1] *= -1.0
    scores = matrix @ vt[:2].T
    variance = singular**2 / (len(matrix) - 1)
    variance_ratio = variance / variance.sum()
    return scores, variance_ratio


def plot_fig_alcalase() -> tuple[Path, tuple[int, int], dict]:
    _setup_arcadia("phaeo-addendum-alcalase")
    fields = pd.read_csv(FIELD_SUMMARY_CSV, dtype={"treatment": str, "trial": str})
    alc_fields = fields[fields["experiment"] == "alcalase"].copy()
    manual = pd.read_csv(MANUAL_ALCALASE_CSV, dtype={"treatment": str})
    morph = pd.read_csv(MORPHOTYPE_FIELDS_CSV, dtype={"treatment": str, "trial": str})
    alc_morph = morph[morph["experiment"] == "alcalase"].copy()
    cells = pd.read_csv(CELL_FEATURES_CSV, dtype={"treatment": str, "trial": str})
    alc_cells = cells[cells["experiment"] == "alcalase"].reset_index(drop=True)

    width, row_h = apc.mpl.get_figure_dimensions("full_wide")
    fig_h = row_h * 2.34
    fig = plt.figure(figsize=(width, fig_h))

    # Top row: Panel A (two shared-y subpanels for Silica depleted & Silica replete)
    y_top, h_top = 0.605, 0.325
    ax_a1 = fig.add_axes((0.080, y_top, 0.395, h_top))
    ax_a2 = fig.add_axes((0.515, y_top, 0.395, h_top))

    # Bottom row: Panel B (100% stacked morphotypes) and Panel C (PCA trajectory)
    y_bot, h_bot = 0.080, 0.340
    ax_b = fig.add_axes((0.080, y_bot, 0.415, h_bot))
    ax_c = fig.add_axes((0.580, y_bot, 0.390, h_bot))

    silica_configs = [
        ("minus", "Silica depleted", str(apc.amber), ax_a1),
        ("plus", "Silica replete", str(apc.aegean), ax_a2),
    ]

    alcalase_stats = {}
    for idx, (sil_key, sil_label, sil_color, ax) in enumerate(silica_configs):
        sub = alc_fields[alc_fields["silica"] == sil_key]
        hand = manual[manual["silica"] == sil_key]
        for d_idx, dose in enumerate(ALCALASE_DOSES):
            part = sub[sub["treatment"] == dose].sort_values("field")
            vals = part["protoplast_percent"].to_numpy(dtype=float)
            jit = np.linspace(-0.13, 0.13, len(vals)) if len(vals) > 1 else np.zeros(len(vals))
            ax.scatter(
                np.full(len(vals), d_idx) + jit,
                vals,
                s=28,
                color=sil_color,
                alpha=0.72,
                linewidths=0,
                zorder=2,
            )
            mean_val = float(vals.mean())
            ax.scatter(
                [d_idx],
                [mean_val],
                s=64,
                marker="D",
                color=sil_color,
                edgecolors=str(apc.charcoal),
                linewidths=1.0,
                zorder=4,
            )
            man_val = float(hand.loc[hand["treatment"] == dose, "manual_percent"].iloc[0])
            ax.scatter(
                [d_idx + 0.18],
                [man_val],
                s=54,
                marker="s",
                facecolors="white",
                edgecolors=str(apc.charcoal),
                linewidths=1.5,
                zorder=5,
            )
            alcalase_stats[(sil_key, dose)] = (mean_val, man_val)

        ax.set_xlim(-0.45, 4.55)
        ax.set_ylim(-2.5, 65)
        ax.set_xticks(range(len(ALCALASE_DOSES)))
        ax.set_xticklabels(ALCALASE_DOSES)
        ax.set_xlabel("Alcalase (U/mL)")
        if idx == 0:
            ax.set_ylabel("Protoplast-like cells (%)")
            _panel_title(ax, "A", f"{sil_label} (UTEX{NBSP}646)")
        else:
            ax.set_yticklabels([])
            ax.set_title(
                f"{sil_label} (UTEX{NBSP}646)",
                loc="left",
                fontsize=plt.rcParams["figure.titlesize"] * 0.85,
                fontweight="bold",
                color=str(apc.charcoal),
                pad=10,
            )
        apc.mpl.style_plot(ax, monospaced_axes="y", categorical_axes="x")

    # Legend for Panel A in upper right margin / inside ax_a2 upper right
    handles_a = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=str(apc.charcoal), alpha=0.65, markersize=6.5, label="Cellpose field (n = 5)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=str(apc.charcoal), markeredgewidth=1.2, markersize=7.0, label="Cellpose mean"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white", markeredgecolor=str(apc.charcoal), markeredgewidth=1.5, markersize=7.0, label="2022 manual count"),
    ]
    ax_a2.legend(handles=handles_a, frameon=False, loc="upper right", fontsize=11.5)

    # Panel B: 100% stacked bar chart across Silica depleted and Silica replete
    x_minus = np.arange(len(ALCALASE_DOSES), dtype=float)
    gap = 1.15
    x_plus = x_minus + len(ALCALASE_DOSES) + gap
    all_x = np.concatenate([x_minus, x_plus])

    fus_vals, oval_vals, tri_vals = [], [], []
    for sil_key in ("minus", "plus"):
        sub_m = alc_morph[alc_morph["silica"] == sil_key]
        for dose in ALCALASE_DOSES:
            part_m = sub_m[sub_m["treatment"] == dose]
            f_m = float(part_m["fusiform_percent"].mean())
            o_m = float(part_m["oval_percent"].mean())
            t_m = float(part_m["triradiate_percent"].mean())
            total = f_m + o_m + t_m
            fus_vals.append(100.0 * f_m / total)
            oval_vals.append(100.0 * o_m / total)
            tri_vals.append(100.0 * t_m / total)

    fus_arr = np.asarray(fus_vals)
    oval_arr = np.asarray(oval_vals)
    tri_arr = np.asarray(tri_vals)

    bar_w = 0.72
    ax_b.bar(all_x, fus_arr, width=bar_w, color=str(apc.charcoal), alpha=0.88, label="Fusiform")
    ax_b.bar(all_x, oval_arr, width=bar_w, bottom=fus_arr, color=str(apc.aegean), label="Oval-like")
    ax_b.bar(all_x, tri_arr, width=bar_w, bottom=fus_arr + oval_arr, color=str(apc.amber), label="Triradiate")

    divider_x = 0.5 * (x_minus[-1] + x_plus[0])
    ax_b.axvline(divider_x, color=str(apc.chateau), linestyle="--", linewidth=1.0, zorder=1)

    ax_b.set_xlim(-0.65, x_plus[-1] + 0.65)
    ax_b.set_ylim(0, 114)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_xticks(all_x)
    ax_b.set_xticklabels(ALCALASE_DOSES * 2, fontsize=12.0)
    ax_b.set_xlabel("Alcalase (U/mL)")
    ax_b.set_ylabel("Morphotype composition (%)")
    ax_b.text(np.mean(x_minus), 103.5, "Silica depleted", ha="center", va="bottom", fontsize=12.5, fontweight="bold", color=str(apc.charcoal))
    ax_b.text(np.mean(x_plus), 103.5, "Silica replete", ha="center", va="bottom", fontsize=12.5, fontweight="bold", color=str(apc.charcoal))
    _panel_title(ax_b, "B", "Three-morphotype classifier balance", pad=28)
    apc.mpl.style_plot(ax_b, monospaced_axes="y", categorical_axes="x")

    handles_b = [
        Patch(facecolor=str(apc.charcoal), alpha=0.88, label="Fusiform"),
        Patch(facecolor=str(apc.aegean), label="Oval-like"),
        Patch(facecolor=str(apc.amber), label="Triradiate"),
    ]
    ax_b.legend(
        handles=handles_b,
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        fontsize=11.5,
        columnspacing=1.0,
        handlelength=1.2,
    )

    # Panel C: Clean Alcalase PCA dose trajectory
    scores, variance_ratio = _compute_alcalase_pca(alc_cells)
    x_lim = (-4.8, 4.8)
    y_lim = (-2.6, 2.8)
    in_bounds = (
        (scores[:, 0] >= x_lim[0])
        & (scores[:, 0] <= x_lim[1])
        & (scores[:, 1] >= y_lim[0])
        & (scores[:, 1] <= y_lim[1])
    )
    ax_c.hexbin(
        scores[in_bounds, 0],
        scores[in_bounds, 1],
        gridsize=28,
        extent=(x_lim[0], x_lim[1], y_lim[0], y_lim[1]),
        mincnt=2,
        cmap="Greys",
        alpha=0.30,
        linewidths=0,
        zorder=1,
    )

    # Explicit non-overlapping label anchor coordinates (x_txt, y_txt) with leader lines
    label_positions = {
        ("minus", "0"): (-3.15, -0.82),
        ("plus", "0"): (-2.12, -1.32),
        ("plus", "1.0"): (-3.05, 0.30),
        ("minus", "1.5"): (-2.18, 0.80),
        ("minus", "1.0"): (-1.18, -0.90),
        ("plus", "1.5"): (-1.18, 0.82),
        ("minus", "0.3"): (-0.38, -0.82),
        ("plus", "0.6"): (-0.28, 0.84),
        ("minus", "0.6"): (0.48, -0.58),
        ("plus", "0.3"): (1.58, 0.78),
    }

    traj_specs = [
        ("minus", "Silica depleted", str(apc.amber), "o", "-"),
        ("plus", "Silica replete", str(apc.aegean), "s", "--"),
    ]
    for sil_key, sil_label, color, marker, ls in traj_specs:
        mask_s = alc_cells["silica"].to_numpy() == sil_key
        pts = []
        for dose in ALCALASE_DOSES:
            mask_d = mask_s & (alc_cells["treatment"].to_numpy() == dose)
            med = np.median(scores[mask_d], axis=0)
            pts.append(med)
        pts_arr = np.vstack(pts)
        ax_c.plot(
            pts_arr[:, 0],
            pts_arr[:, 1],
            color=color,
            linestyle=ls,
            linewidth=2.2,
            zorder=3,
        )
        ax_c.scatter(
            pts_arr[:, 0],
            pts_arr[:, 1],
            s=76,
            marker=marker,
            color=color,
            edgecolors=str(apc.charcoal),
            linewidths=1.0,
            label=sil_label,
            zorder=4,
        )
        txt_color = color if sil_key == "plus" else "#B85635"
        for dose, med in zip(ALCALASE_DOSES, pts_arr):
            tx, ty = label_positions[(sil_key, dose)]
            ax_c.annotate(
                dose,
                xy=(float(med[0]), float(med[1])),
                xytext=(tx, ty),
                fontsize=10.8,
                fontfamily="Atkinson Hyperlegible Mono",
                fontweight="bold",
                color=txt_color,
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.86},
                arrowprops={"arrowstyle": "-", "color": txt_color, "lw": 0.85, "alpha": 0.72, "shrinkA": 2, "shrinkB": 4},
                zorder=5,
            )

    pc1_pct = int(round(100.0 * float(variance_ratio[0])))
    pc2_pct = int(round(100.0 * float(variance_ratio[1])))
    ax_c.set_xlim(*x_lim)
    ax_c.set_ylim(*y_lim)
    ax_c.set_xlabel(f"PC1 ({pc1_pct}% {ENDASH} circularity vs. size & elongation)")
    ax_c.set_ylabel(f"PC2 ({pc2_pct}% {ENDASH} Hu symmetry moments & width)")
    _panel_title(ax_c, "C", "Single-cell PCA dose trajectory (U/mL)", pad=28)
    apc.mpl.style_plot(ax_c, monospaced_axes="both")
    ax_c.legend(frameon=False, loc="upper left", fontsize=11.5)

    out_png = OUT_DIR / "fig_addendum_alcalase.png"
    dims = _save_untemplated(fig, out_png)
    return out_png, dims, {
        "pc1_pct": pc1_pct,
        "pc2_pct": pc2_pct,
        "n_cells": int(len(alc_cells)),
        "alcalase_stats": alcalase_stats,
    }


# ---------------------------------------------------------------------------
# Figure 3: Cytoskeletal drug superplot across 5 dates + 6/9 manual overlay
# ---------------------------------------------------------------------------
def _manual_6_9_by_drug() -> dict[str, float]:
    prism = pd.read_csv(PRISM_CSV)
    sub = prism[
        (prism["source_file"] == "ActinDrugsCombo.pzfx")
        & (prism["table"] == "6-9-22 Protoplast")
    ]
    name_map = {
        "1% DMSO": "1% DMSO",
        "2.5% DMSO": "2.5% DMSO",
        "10 uM Lat B": f"10 {MU}M Lat B",
        "25 uM Lat B": f"25 {MU}M Lat B",
        "100 uM Bleb": f"100 {MU}M blebbistatin",
        "250 uM Bleb": f"250 {MU}M blebbistatin",
        "100 uM CK-666": f"100 {MU}M CK-666",
        "250 uM CK-666": f"250 {MU}M CK-666",
        "100 uM CK-689": f"100 {MU}M CK-689",
        "250 uM CK-689": f"250 {MU}M CK-689",
        "100 uM SMIFH2": f"100 {MU}M SMIFH2",
        "250 uM SMIFH2": f"250 {MU}M SMIFH2",
        "1 uM Jasplakinolide": f"1 {MU}M jasplakinolide",
        "5 uM Jasplakinolide": f"5 {MU}M jasplakinolide",
        "10 uM Jasplakinolide": f"10 {MU}M jasplakinolide",
    }
    out = {}
    for _, row in sub.iterrows():
        key = name_map.get(str(row["row_title"]).strip())
        if key is not None:
            out[key] = float(row["value"])
    return out


def plot_fig_drugs() -> tuple[Path, tuple[int, int], dict]:
    _setup_arcadia("phaeo-addendum-drugs")
    fields = pd.read_csv(FIELD_SUMMARY_CSV, dtype={"treatment": str, "trial": str})
    drugs = fields[
        (fields["experiment"] == "drug")
        & (fields["strain"] == "UTEX646")
        & (fields["trial"].isin(TRIALS))
    ].copy()
    manual_69 = _manual_6_9_by_drug()

    width, row_h = apc.mpl.get_figure_dimensions("full_wide")
    fig_h = row_h * 2.15
    fig = plt.figure(figsize=(width, fig_h))

    # Leave right margin for clean outside legend and bottom margin for two-tier grouped labels
    ax_a = fig.add_axes((0.068, 0.565, 0.725, 0.355))
    ax_b = fig.add_axes((0.068, 0.135, 0.725, 0.355))

    offsets = np.linspace(-0.14, 0.14, len(TRIALS))
    dividers = [1.5, 3.5, 5.5, 7.5, 9.5, 11.5]

    for idx, (ax, sil_key, title_txt) in enumerate(
        [
            (ax_a, "plus", f"Silica replete (UTEX{NBSP}646, Trials{NBSP}1{ENDASH}2)"),
            (ax_b, "minus", f"Silica depleted (UTEX{NBSP}646, Trials{NBSP}1{ENDASH}2)"),
        ]
    ):
        sub = drugs[drugs["silica"] == sil_key]
        for div_x in dividers:
            ax.axvline(div_x, color=str(apc.chateau), linestyle=":", linewidth=0.9, alpha=0.75, zorder=0)

        for trial, off in zip(TRIALS, offsets):
            for c_idx, treat in enumerate(DRUG_ORDER):
                vals = (
                    sub.loc[(sub["trial"] == trial) & (sub["treatment"] == treat)]
                    .sort_values("field")["protoplast_percent"]
                    .to_numpy(dtype=float)
                )
                if len(vals) == 0:
                    continue
                x_pos = c_idx + off
                ax.scatter(
                    np.full(len(vals), x_pos),
                    vals,
                    s=19,
                    color=TRIAL_COLORS[trial],
                    alpha=0.58,
                    linewidths=0,
                    zorder=2,
                )
                ax.scatter(
                    [x_pos],
                    [float(vals.mean())],
                    s=52,
                    color=TRIAL_COLORS[trial],
                    edgecolors=str(apc.charcoal),
                    linewidths=0.75,
                    zorder=3,
                )

        # Grand mean of date means
        for c_idx, treat in enumerate(DRUG_ORDER):
            d_means = []
            for trial in TRIALS:
                vals = sub.loc[(sub["trial"] == trial) & (sub["treatment"] == treat), "protoplast_percent"]
                if len(vals):
                    d_means.append(float(vals.mean()))
            if d_means:
                ax.scatter(
                    [c_idx],
                    [float(np.mean(d_means))],
                    s=78,
                    marker="D",
                    color=str(apc.charcoal),
                    zorder=4,
                )

        # Overlay 2022 6/9 manual Prism protoplast percentages on Panel A (silica replete)
        if sil_key == "plus":
            xs_m, ys_m = [], []
            for c_idx, treat in enumerate(DRUG_ORDER):
                if treat in manual_69:
                    xs_m.append(c_idx + offsets[0])  # align directly with 6/9 column offset
                    ys_m.append(manual_69[treat])
            ax.scatter(
                xs_m,
                ys_m,
                s=68,
                marker="s",
                facecolors="none",
                edgecolors=str(apc.charcoal),
                linewidths=1.7,
                zorder=5,
            )

        ax.set_xlim(-0.6, len(DRUG_ORDER) - 0.4)
        ax.set_ylim(-2.5, 76)
        ax.set_yticks([0, 20, 40, 60])
        ax.set_xticks(range(len(DRUG_ORDER)))
        ax.set_ylabel("Protoplast-like cells (%)")
        _panel_title(ax, "A" if idx == 0 else "B", title_txt)
        apc.mpl.style_plot(ax, monospaced_axes="y", categorical_axes="x")

        if idx == 0:
            ax.set_xticklabels([])
            ax.tick_params(axis="x", bottom=True, labelbottom=False)
        else:
            ax.set_xticklabels(DRUG_DOSE_TICKS, fontsize=11.0, rotation=28, ha="right", rotation_mode="anchor")
            # Add clean compound group brackets and names underneath dose ticks
            for grp_name, start_i, end_i in DRUG_GROUPS:
                mid_x = 0.5 * (start_i + end_i)
                y_line = -17.5
                if start_i < end_i:
                    ax.plot(
                        [start_i - 0.28, end_i + 0.28],
                        [y_line, y_line],
                        color=str(apc.charcoal),
                        linewidth=1.1,
                        clip_on=False,
                    )
                ax.text(
                    mid_x,
                    -20.5,
                    grp_name,
                    ha="center",
                    va="top",
                    fontsize=11.5,
                    fontweight="bold",
                    color=str(apc.charcoal),
                    clip_on=False,
                )

    # Clean outside right legend
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TRIAL_COLORS[t], markeredgecolor=str(apc.charcoal), markeredgewidth=0.7, markersize=7.5, label=TRIAL_LABELS[t])
        for t in TRIALS
    ] + [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=str(apc.charcoal), alpha=0.45, markersize=5.5, label="Single field"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=str(apc.charcoal), markersize=7.5, label="Mean of trials"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="none", markeredgecolor=str(apc.charcoal), markeredgewidth=1.7, markersize=7.5, label="2022 manual count (Trial 1)"),
    ]
    fig.legend(
        handles=legend_handles,
        title="Trial\n& summary markers",
        frameon=False,
        loc="center left",
        bbox_to_anchor=(0.805, 0.54),
        fontsize=11.0,
        title_fontsize=11.5,
    )

    bleb250_69 = float(
        drugs.loc[
            (drugs["silica"] == "plus")
            & (drugs["trial"] == "6_9")
            & (drugs["treatment"] == f"250 {MU}M blebbistatin"),
            "protoplast_percent",
        ].mean()
    )
    bleb100_69 = float(
        drugs.loc[
            (drugs["silica"] == "plus")
            & (drugs["trial"] == "6_9")
            & (drugs["treatment"] == f"100 {MU}M blebbistatin"),
            "protoplast_percent",
        ].mean()
    )

    out_png = OUT_DIR / "fig_addendum_drugs.png"
    dims = _save_untemplated(fig, out_png)
    return out_png, dims, {
        "bleb250_69_cellpose": bleb250_69,
        "bleb250_69_manual": manual_69[f"250 {MU}M blebbistatin"],
        "bleb100_69_cellpose": bleb100_69,
        "bleb100_69_manual": manual_69[f"100 {MU}M blebbistatin"],
    }


# ---------------------------------------------------------------------------
# Figure 4: Field-median shape heatmap (Silica replete & Silica depleted)
# ---------------------------------------------------------------------------
def _load_heatmap_helpers():
    spec15 = importlib.util.spec_from_file_location(
        "drug_heatmap_html", ROOT / "scripts" / "15_drug_feature_heatmap.py"
    )
    mod15 = importlib.util.module_from_spec(spec15)
    spec15.loader.exec_module(mod15)

    spec16 = importlib.util.spec_from_file_location(
        "drug_heatmap_static", ROOT / "scripts" / "16_plot_drug_heatmap_static.py"
    )
    mod16 = importlib.util.module_from_spec(spec16)
    spec16.loader.exec_module(mod16)
    return mod15, mod16


def plot_fig_drug_heatmap() -> tuple[Path, tuple[int, int], dict]:
    _setup_arcadia("phaeo-addendum-drug-heatmap")
    mod15, mod16 = _load_heatmap_helpers()

    frame = mod15.load_frame()
    counts = mod15.field_counts(frame)
    treatments, _notes = mod15.kept_treatments(counts)
    records = mod15.collect_fields(frame, treatments)
    panels_payload, grids, _skipped = mod15.build_panels(records, treatments)

    n_rows = len(mod15.FEATURES)
    n_cols = len(treatments)
    stacked = np.concatenate([g.ravel() for g in grids])
    limit = mod15.color_limit(stacked)
    cmap = apc.gradients.red_blue.to_mpl_cmap().reversed()

    x_labels = [mod16._drug_display_label(short, full) for full, short, _ctrl in treatments]
    y_labels = [label.replace(f" ({MU}", f"{NBSP}({MU}") for _key, label in mod15.FEATURES]

    left_in = 3.10
    right_in = 1.55
    top_in = 0.92
    panel_gap_in = 0.50
    row_h_in = 0.37
    cb_gap_in = 0.22
    cb_w_in = 0.22
    x_label_pt = 13.0
    y_label_pt = 13.5
    anno_pt = 11.5

    from matplotlib import font_manager

    resolved_font = SANS_FONT if SANS_FONT.exists() else Path(font_manager.findfont("DejaVu Sans"))
    font = ImageFont.truetype(str(resolved_font), int(round(x_label_pt)))
    longest_x_in = max(float(font.getlength(lbl)) / 72.0 for lbl in x_labels)
    bottom_in = longest_x_in + 0.36

    width, _ = apc.mpl.get_figure_dimensions("full_wide")
    panel_h_in = n_rows * row_h_in
    height = top_in + 2 * panel_h_in + panel_gap_in + bottom_in
    axes_w = width - left_in - right_in

    fig = plt.figure(figsize=(width, height))
    y_top_panel = bottom_in + panel_h_in + panel_gap_in
    y_bot_panel = bottom_in

    panel_specs = [
        ("A", panels_payload[0], grids[0], y_top_panel, False),
        ("B", panels_payload[1], grids[1], y_bot_panel, True),
    ]

    star_summary = {}
    last_im = None
    for letter_tag, panel_info, grid, y0_in, show_x in panel_specs:
        ax = fig.add_axes((left_in / width, y0_in / height, axes_w / width, panel_h_in / height))
        last_im = ax.imshow(
            grid,
            cmap=cmap,
            vmin=-limit,
            vmax=limit,
            aspect="auto",
            interpolation="nearest",
            origin="upper",
        )
        ax.set_yticks(list(range(n_rows)))
        ax.set_yticklabels(y_labels)
        ax.set_xticks(list(range(n_cols)))
        ax.set_xticklabels(x_labels if show_x else [])
        apc.mpl.style_plot(ax, categorical_axes="both")
        ax.tick_params(axis="y", labelsize=y_label_pt)
        if show_x:
            ax.tick_params(axis="x", labelsize=x_label_pt, pad=7)
            for lbl in ax.get_xticklabels():
                lbl.set_rotation(90)
                lbl.set_ha("right")
                lbl.set_va("center")
                lbl.set_rotation_mode("anchor")
                lbl.set_clip_on(False)
        else:
            ax.tick_params(axis="x", bottom=False, labelbottom=False)

        fig.text(
            left_in / width,
            (y0_in + panel_h_in + 0.09) / height,
            f"{letter_tag}   {panel_info['title']} (UTEX{NBSP}646, Trials{NBSP}1{ENDASH}2)",
            ha="left",
            va="bottom",
            fontsize=plt.rcParams["figure.titlesize"] * 0.88,
            fontweight="bold",
            color=str(apc.charcoal),
        )

        by_rc = {(c["row"], c["col"]): c for c in panel_info["cells"]}
        panel_stars = 0
        for r in range(n_rows):
            for c in range(n_cols):
                cell = by_rc[(r, c)]
                if cell["blank"]:
                    continue
                if cell["star"]:
                    panel_stars += 1
                val = float(grid[r, c])
                rgba = cmap((val + limit) / (2.0 * limit))
                label_txt = mod16._signed_int(val, star=bool(cell["star"]), dagger=bool(cell["ck"]))
                ax.text(
                    c,
                    r,
                    label_txt,
                    ha="center",
                    va="center",
                    fontsize=anno_pt,
                    color=mod16._text_color(rgba),
                    fontfamily="Atkinson Hyperlegible Mono",
                    clip_on=False,
                    zorder=3,
                )
        star_summary[panel_info["title"]] = panel_stars

    cb_x = (left_in + axes_w + cb_gap_in) / width
    cb_y = y_bot_panel / height
    cb_h = (2 * panel_h_in + panel_gap_in) / height
    cax = fig.add_axes((cb_x, cb_y, cb_w_in / width, cb_h))
    cbar = fig.colorbar(last_im, cax=cax)
    cbar.set_label("Percent difference from matched DMSO (%)", fontsize=13.5)
    ticks = mod15.colorbar_ticks(limit)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([mod15.plain_integer(t) for t in ticks])
    cbar.ax.tick_params(labelsize=12)
    for tick in cbar.ax.get_yticklabels():
        tick.set_fontfamily("Atkinson Hyperlegible Mono")

    fig.text(
        left_in / width,
        (height - 0.10) / height,
        f"* Holm-adjusted p{NBSP}<{NBSP}0.05 vs. matched DMSO (1% or 2.5%)\n"
        f"\u2020 Holm-adjusted p{NBSP}<{NBSP}0.05 for CK-666 vs. CK-689 at matched doses (none significant)",
        ha="left",
        va="top",
        fontsize=10.5,
        linespacing=1.35,
        color=str(apc.charcoal),
    )

    out_png = OUT_DIR / "fig_addendum_drug_heatmap.png"
    dims = _save_untemplated(fig, out_png)
    return out_png, dims, {"limit": limit, "stars": star_summary}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p1, d1, s1 = plot_fig_growth()
    print(f"1. {p1.relative_to(ROOT)}: {d1[0]}x{d1[1]} px | {s1}")

    p2, d2, s2 = plot_fig_alcalase()
    print(f"2. {p2.relative_to(ROOT)}: {d2[0]}x{d2[1]} px | PC1={s2['pc1_pct']}%, PC2={s2['pc2_pct']}%, cells={s2['n_cells']}")

    p3, d3, s3 = plot_fig_drugs()
    print(f"3. {p3.relative_to(ROOT)}: {d3[0]}x{d3[1]} px | {s3}")

    p4, d4, s4 = plot_fig_drug_heatmap()
    print(f"4. {p4.relative_to(ROOT)}: {d4[0]}x{d4[1]} px | {s4}")


if __name__ == "__main__":
    main()
