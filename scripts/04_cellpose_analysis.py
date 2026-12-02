"""Score Cellpose cells as protoplast-like and compare them with the hand counts.

The shape rule is fixed from published cell sizes. It is not adjusted to match
the Prism percentages.

A counted cell is an object that does not touch the image border and whose
area is between 8 and 150 µm². de Martino et al. 2007 give fusiform widths of
about 3 µm. An 8 µm² floor is above a 3 µm-wide sliver. A 150 µm² ceiling is
below two typical cells lying side by side.

A protoplast-like cell, inside that gate, has aspect ratio at most 1.5 and
circularity at least 0.70. Fusiform cells in these tables have aspect ratios
of about 3 to 5, so they fail the aspect cut.

Fields whose filenames mark a stain, a time lapse, or a crop are left out of
the comparison. Empty measurement files are skipped.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import arcadia_pycolor as apc

ROOT = Path(__file__).resolve().parents[1]
CELLPOSE = ROOT / "data" / "cellpose"
PRISM = ROOT / "data" / "prism_extracted" / "prism_values.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures" / "cellpose"

MIN_AREA_UM2 = 8.0
MAX_AREA_UM2 = 150.0
MAX_ASPECT = 1.5
MIN_CIRCULARITY = 0.70

SKIP_NAME = re.compile(r"DAPI|SPY|Phal|FastAct|TL\d|_TL|Crop|marked|SORA|Tub", re.I)
TRIALS = ["6_9", "6_15", "8_23", "8_24", "10_06"]
TRIAL_LABELS = {
    "6_9": "Trial 1",
    "6_15": "Trial 2",
    "8_23": "Trial 3",
    "8_24": "Trial 4",
    "10_06": "Trial 5",
}
TRIAL_COLORS = {
    "6_9": str(apc.aegean),
    "6_15": str(apc.seaweed),
    "8_23": str(apc.rose),
    "8_24": str(apc.amber),
    "10_06": str(apc.dragon),
}
DRUG_ORDER = [
    "1% DMSO",
    "2.5% DMSO",
    "10 \u03bcM Lat B",
    "25 \u03bcM Lat B",
    "100 \u03bcM blebbistatin",
    "250 \u03bcM blebbistatin",
    "100 \u03bcM CK-666",
    "250 \u03bcM CK-666",
    "100 \u03bcM CK-689",
    "250 \u03bcM CK-689",
    "100 \u03bcM SMIFH2",
    "250 \u03bcM SMIFH2",
    "1 \u03bcM jasplakinolide",
    "5 \u03bcM jasplakinolide",
    "10 \u03bcM jasplakinolide",
]
DRUG_LABELS = [
    "1% DMSO",
    "2.5% DMSO",
    "Lat B 10",
    "Lat B 25",
    "Bleb 100",
    "Bleb 250",
    "CK-666 100",
    "CK-666 250",
    "CK-689 100",
    "CK-689 250",
    "SMIFH2 100",
    "SMIFH2 250",
    "Jasp 1",
    "Jasp 5",
    "Jasp 10",
]

COUNT_GROUPS = {
    "fig3_alcalase_gradient": "alcalase",
    "fig5_silica_alcalase": "silica",
    "fig7_trial1": "drug",
    "fig7_trial2": "drug",
    "fig7_replication_0823": "drug",
    "fig7_replication_0824": "drug",
    "fig7_replication_1006": "drug",
}


def _condition_from_stem(group: str, stem: str) -> dict | None:
    if SKIP_NAME.search(stem):
        return None
    strain = "CCMP2560" if stem.startswith("2560") else "UTEX646" if stem.startswith("646") else None
    silica = None
    if re.search(r"SiMinus|Si-", stem, re.I):
        silica = "minus"
    elif re.search(r"SiPlus|Si\+|SiPlu", stem, re.I):
        silica = "plus"

    if group == "fig3_alcalase_gradient":
        dose = re.search(r"(0\.3|0\.6|1\.0|1\.5)\s*U", stem, re.I)
        if re.search(r"NoTreat|NT", stem, re.I):
            treatment = "0"
        elif dose:
            treatment = dose.group(1)
        else:
            return None
        return {
            "experiment": "alcalase",
            "strain": strain or "UTEX646",
            "silica": silica or "minus",
            "treatment": treatment,
            "trial": "5_11",
        }

    if group == "fig5_silica_alcalase":
        if re.search(r"Gly", stem, re.I):
            treatment = "glycerol"
        elif re.search(r"Alcalase|Alc", stem, re.I):
            treatment = "alcalase"
        elif re.search(r"NoTreat|NT", stem, re.I):
            treatment = "untreated"
        else:
            return None
        if strain is None or silica is None:
            return None
        return {
            "experiment": "silica",
            "strain": strain,
            "silica": silica,
            "treatment": treatment,
            "trial": "7_15",
        }

    drug = _drug_label(stem)
    if drug is None or strain is None:
        return None
    trial = {
        "fig7_trial1": "6_9",
        "fig7_trial2": "6_15",
        "fig7_replication_0823": "8_23",
        "fig7_replication_0824": "8_24",
        "fig7_replication_1006": "10_06",
    }[group]
    return {
        "experiment": "drug",
        "strain": strain,
        "silica": silica or "plus",
        "treatment": drug,
        "trial": trial,
    }


def _drug_label(stem: str) -> str | None:
    text = stem.lower().replace(" ", "").replace("_", "")
    if "dmso" in text:
        if "2.5" in text:
            return "2.5% DMSO"
        return "1% DMSO"
    if "latb" in text or "latrunculin" in text:
        if "25" in text and "250" not in text:
            return "25 \u03bcM Lat B"
        return "10 \u03bcM Lat B"
    if "bleb" in text:
        if "(+)" in text or "plusbleb" in text:
            if "250" in text:
                return "250 \u03bcM (+)-blebbistatin"
            return "100 \u03bcM (+)-blebbistatin"
        if "250" in text:
            return "250 \u03bcM blebbistatin"
        return "100 \u03bcM blebbistatin"
    if "ck666" in text or "ck-666" in text:
        if "250" in text:
            return "250 \u03bcM CK-666"
        return "100 \u03bcM CK-666"
    if "ck689" in text or "ck-689" in text:
        if "250" in text:
            return "250 \u03bcM CK-689"
        return "100 \u03bcM CK-689"
    if "smif" in text:
        if "250" in text:
            return "250 \u03bcM SMIFH2"
        return "100 \u03bcM SMIFH2"
    if "jasp" in text:
        if "10um" in text:
            return "10 \u03bcM jasplakinolide"
        if "5um" in text:
            return "5 \u03bcM jasplakinolide"
        return "1 \u03bcM jasplakinolide"
    if "alcalase" in text or "0.3u" in text:
        return None
    return None


# Position, border flags, and exact duplicates (pixel copies of the µm columns)
# are not phenotype features. Orientation is an angle relative to the image,
# not to the cell.
FEATURE_GROUPS = {
    "shape": (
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
    ),
    "intensity": (
        "intensity_mean",
        "intensity_sd",
        "intensity_min",
        "intensity_max",
        "mean_cellprob",
        "max_cellprob",
    ),
    "moments": (
        "moments_hu-0",
        "moments_hu-1",
        "moments_hu-2",
        "moments_hu-3",
        "moments_hu-4",
        "moments_hu-5",
        "moments_hu-6",
        "inertia_tensor_eigvals-0",
        "inertia_tensor_eigvals-1",
    ),
}
FEATURE_LABELS = {
    "aspect_ratio": "Aspect ratio",
    "circularity": "Circularity",
    "solidity": "Solidity",
    "eccentricity": "Eccentricity",
    "extent": "Extent",
    "area_um2": "Area (\u03bcm\u00b2)",
    "major_axis_um": "Major axis (\u03bcm)",
    "minor_axis_um": "Minor axis (\u03bcm)",
    "perimeter_um": "Perimeter (\u03bcm)",
    "equivalent_diameter_um": "Equivalent diameter (\u03bcm)",
    "feret_diameter_max_um": "Max Feret diameter (\u03bcm)",
    "intensity_mean": "Mean intensity",
    "intensity_sd": "Intensity SD",
    "intensity_min": "Min intensity",
    "intensity_max": "Max intensity",
    "mean_cellprob": "Mean cell probability",
    "max_cellprob": "Max cell probability",
    "moments_hu-0": "Hu moment 1",
    "moments_hu-1": "Hu moment 2",
    "moments_hu-2": "Hu moment 3",
    "moments_hu-3": "Hu moment 4",
    "moments_hu-4": "Hu moment 5",
    "moments_hu-5": "Hu moment 6",
    "moments_hu-6": "Hu moment 7",
    "inertia_tensor_eigvals-0": "Inertia eigenvalue 1",
    "inertia_tensor_eigvals-1": "Inertia eigenvalue 2",
}
PCA_FEATURES = tuple(feature for group in FEATURE_GROUPS.values() for feature in group)


def _cell_rows() -> pd.DataFrame:
    """One row per cell that passes the size and border gate, with the measured features."""
    frames = []
    usecols = ["touches_border", *PCA_FEATURES]
    for path in sorted(CELLPOSE.rglob("*_measurements.csv")):
        group = path.relative_to(CELLPOSE).parts[0]
        if group not in COUNT_GROUPS:
            continue
        stem = path.name.removesuffix("_measurements.csv")
        parsed = _condition_from_stem(group, stem)
        if parsed is None:
            continue
        try:
            table = pd.read_csv(path, usecols=lambda name: name in usecols)
        except (pd.errors.EmptyDataError, ValueError):
            continue
        if table.empty or "area_um2" not in table.columns:
            continue
        kept = table[
            (table["touches_border"] == 0)
            & (table["area_um2"] >= MIN_AREA_UM2)
            & (table["area_um2"] <= MAX_AREA_UM2)
        ]
        if kept.empty:
            continue
        kept = kept.copy()
        for key, value in parsed.items():
            kept[key] = value
        kept["field"] = stem
        frames.append(kept)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _boxes(ax, data: pd.DataFrame, xcol: str, order: list[str], ycol: str) -> None:
    arrays = [data.loc[data[xcol] == name, ycol].dropna().to_numpy() for name in order]
    arrays = [values if len(values) else np.array([np.nan]) for values in arrays]
    drawn = ax.boxplot(
        arrays,
        positions=list(range(len(order))),
        widths=0.6,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": str(apc.charcoal), "linewidth": 1.2},
        whiskerprops={"color": str(apc.charcoal)},
        capprops={"color": str(apc.charcoal)},
        boxprops={"facecolor": str(apc.aegean), "edgecolor": str(apc.charcoal), "linewidth": 0.8},
    )
    del drawn


def _save_tall(path: Path) -> None:
    """Save the figure at its own size.

    save_figure() writes a fixed full-wide box into the shared save kwargs.
    Reusing those kwargs would crop this taller figure down to one row.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    svg = path.with_suffix(".svg")
    plt.savefig(path, dpi=300)
    plt.savefig(svg, dpi=300)
    apc.mpl._fix_svg_fonts_for_illustrator(str(svg))
    plt.close()
    image = Image.open(path).convert("RGBA")
    flat = Image.new("RGB", image.size, (255, 255, 255))
    flat.paste(image, mask=image.split()[-1])
    flat.save(path, dpi=(300, 300))


def plot_feature_grid(
    cells: pd.DataFrame,
    path: Path,
    row_column: str,
    rows: list[tuple[str, str]],
    xcol: str,
    order: list[str],
    tick_labels: list[str],
    xlabel: str,
    features: tuple[str, ...],
) -> None:
    n_cols = 4
    feature_rows = int(np.ceil(len(features) / n_cols))
    width, row_height = apc.mpl.get_figure_dimensions("full_wide")
    fig, axes = plt.subplots(
        feature_rows * len(rows),
        n_cols,
        figsize=(width, row_height * 0.72 * feature_rows * len(rows)),
        layout="constrained",
    )
    axes = np.atleast_2d(axes)
    for row_index, (row_value, row_title) in enumerate(rows):
        subset = cells[cells[row_column] == row_value]
        for feature_index, feature in enumerate(features):
            grid_row = row_index * feature_rows + feature_index // n_cols
            grid_col = feature_index % n_cols
            ax = axes[grid_row, grid_col]
            _boxes(ax, subset, xcol, order, feature)
            ax.set_xticks(range(len(order)), tick_labels, rotation=35, ha="right")
            ax.set_title(
                FEATURE_LABELS[feature],
                loc="left",
                fontsize=plt.rcParams["figure.titlesize"] * 0.62,
            )
            if grid_col == 0:
                ax.set_ylabel(row_title)
            if feature_index // n_cols == feature_rows - 1:
                ax.set_xlabel(xlabel)
            apc.mpl.style_plot(ax, monospaced_axes="y", categorical_axes="x")
        for feature_index in range(len(features), feature_rows * n_cols):
            grid_row = row_index * feature_rows + feature_index // n_cols
            grid_col = feature_index % n_cols
            axes[grid_row, grid_col].axis("off")
    _save_tall(path)


def plot_measured_features(cells: pd.DataFrame) -> None:
    alcalase = cells[cells.experiment == "alcalase"]
    alcalase_rows = [("minus", "Silica depleted"), ("plus", "Silica replete")]
    alcalase_order = ["0", "0.3", "0.6", "1.0", "1.5"]
    for group_name, features in FEATURE_GROUPS.items():
        plot_feature_grid(
            alcalase,
            FIGURES / f"alcalase_{group_name}.png",
            "silica",
            alcalase_rows,
            "treatment",
            alcalase_order,
            alcalase_order,
            "Alcalase (U/mL)",
            features,
        )
    plot_drug_feature_superplots(cells)


def _pca(frame: pd.DataFrame, features: tuple[str, ...]):
    present = [feature for feature in features if feature in frame.columns]
    values = frame[present].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(values.to_numpy(dtype=float)).all(axis=1)
    matrix = values.to_numpy(dtype=float)[finite]
    kept = frame.loc[finite].reset_index(drop=True)
    deviation = matrix.std(axis=0)
    varying = deviation > 1e-8
    matrix = matrix[:, varying]
    names = [feature for feature, keep in zip(present, varying) if keep]
    matrix = (matrix - matrix.mean(axis=0)) / matrix.std(axis=0)
    _u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    for comp in range(min(2, vt.shape[0])):
        if vt[comp, int(np.argmax(np.abs(vt[comp])))] < 0:
            vt[comp] *= -1.0
    scores = matrix @ vt[:2].T
    variance = singular**2 / (len(matrix) - 1)
    variance_ratio = variance / variance.sum()
    return scores, variance_ratio, vt[:2], names, kept


def _complete_features(frame: pd.DataFrame, features: tuple[str, ...]) -> tuple[str, ...]:
    """Keep features that are present for every cell, so one missing column cannot delete a condition."""
    kept = []
    for feature in features:
        if feature not in frame.columns:
            continue
        values = pd.to_numeric(frame[feature], errors="coerce").to_numpy(dtype=float)
        if len(values) and np.isfinite(values).all():
            kept.append(feature)
    return tuple(kept)


def _median_pca(
    ax,
    scores: np.ndarray,
    labels: pd.Series,
    order: list[str],
    colors: list[str],
    connect: bool = True,
    marker: str = "o",
    linestyle: str = "-",
    draw_summary: bool = True,
) -> None:
    points = []
    for name, color in zip(order, colors):
        chosen = labels.to_numpy() == name
        if not np.any(chosen):
            continue
        ax.scatter(
            scores[chosen, 0],
            scores[chosen, 1],
            s=8,
            color=color,
            alpha=0.35,
            linewidths=0,
            rasterized=True,
            zorder=1,
        )
        if not draw_summary:
            continue
        median = np.median(scores[chosen], axis=0)
        points.append(median)
        ax.scatter(
            [median[0]],
            [median[1]],
            s=90,
            color=color,
            marker=marker,
            edgecolors=str(apc.charcoal),
            linewidths=0.8,
            zorder=3,
            label=name,
        )
    if connect and len(points) > 1:
        path = np.vstack(points)
        ax.plot(path[:, 0], path[:, 1], color=str(apc.charcoal), linewidth=0.8, linestyle=linestyle, zorder=2)


def plot_pca(cells: pd.DataFrame) -> None:
    colors = [
        str(apc.charcoal),
        str(apc.aegean),
        str(apc.seaweed),
        str(apc.amber),
        str(apc.rose),
        str(apc.dragon),
        str(apc.chateau),
    ]
    alcalase = cells[cells.experiment == "alcalase"].copy()
    alcalase_features = _complete_features(alcalase, PCA_FEATURES)
    scores, variance_ratio, loadings, names, kept = _pca(alcalase, alcalase_features)
    doses = ["0", "0.3", "0.6", "1.0", "1.5"]
    width, height = apc.mpl.get_figure_dimensions("full_wide")
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    median_rows = []
    for silica, marker, linestyle in (("minus", "o", "-"), ("plus", "s", "--")):
        chosen = kept.silica.to_numpy() == silica
        labels = kept.loc[chosen, "treatment"].reset_index(drop=True)
        prefix = "Depleted " if silica == "minus" else "Replete "
        named = labels.map(lambda dose, prefix=prefix: f"{prefix}{dose}")
        _median_pca(
            ax,
            scores[chosen],
            named,
            [f"{prefix}{dose}" for dose in doses],
            colors,
            marker=marker,
            linestyle=linestyle,
        )
        for dose in doses:
            picked = labels.to_numpy() == dose
            if not np.any(picked):
                continue
            median = np.median(scores[chosen][picked], axis=0)
            median_rows.append(
                {"experiment": "alcalase", "panel": silica, "condition": dose, "PC1": median[0], "PC2": median[1]}
            )
    x_low, x_high = np.percentile(scores[:, 0], [0.5, 99.5])
    y_low, y_high = np.percentile(scores[:, 1], [0.5, 99.5])
    ax.set_xlim(x_low - 0.08 * (x_high - x_low), x_high + 0.08 * (x_high - x_low))
    ax.set_ylim(y_low - 0.08 * (y_high - y_low), y_high + 0.08 * (y_high - y_low))
    ax.set_xlabel(f"PC1 ({100 * variance_ratio[0]:.0f}%)")
    ax.set_ylabel(f"PC2 ({100 * variance_ratio[1]:.0f}%)")
    fig.legend(frameon=False, loc="outside right center", title="U/mL")
    apc.mpl.style_plot(ax, monospaced_axes="both")
    _save_tall(FIGURES / "pca_alcalase.png")

    drugs = cells[
        (cells.experiment == "drug") & (cells.strain == "UTEX646") & (cells.silica == "plus")
    ].copy()
    drug_features = _complete_features(drugs, PCA_FEATURES)
    drug_scores, drug_variance, _drug_loadings, _drug_names, drug_kept = _pca(drugs, drug_features)
    order = [
        "1% DMSO",
        "2.5% DMSO",
        "10 \u03bcM Lat B",
        "25 \u03bcM Lat B",
        "100 \u03bcM blebbistatin",
        "250 \u03bcM blebbistatin",
        "100 \u03bcM CK-666",
        "250 \u03bcM CK-666",
        "100 \u03bcM CK-689",
        "250 \u03bcM CK-689",
        "100 \u03bcM SMIFH2",
        "250 \u03bcM SMIFH2",
        "1 \u03bcM jasplakinolide",
        "5 \u03bcM jasplakinolide",
        "10 \u03bcM jasplakinolide",
    ]
    short = [
        "1% DMSO",
        "2.5% DMSO",
        "Lat B 10",
        "Lat B 25",
        "Bleb 100",
        "Bleb 250",
        "CK-666 100",
        "CK-666 250",
        "CK-689 100",
        "CK-689 250",
        "SMIFH2 100",
        "SMIFH2 250",
        "Jasp 1",
        "Jasp 5",
        "Jasp 10",
    ]
    drug_colors = (colors * ((len(short) // len(colors)) + 1))[: len(short)]
    fig, ax = plt.subplots(figsize=apc.mpl.get_figure_dimensions("full_wide"), layout="constrained")
    renamed = drug_kept["treatment"].map(dict(zip(order, short)))
    _median_pca(ax, drug_scores, renamed, short, drug_colors, connect=False, draw_summary=False)
    date_markers = ["o", "s", "D", "^", "v"]
    for trial, marker in zip(TRIALS, date_markers):
        for name, color in zip(short, drug_colors):
            picked = (renamed.to_numpy() == name) & (drug_kept["trial"].to_numpy() == trial)
            if not np.any(picked):
                continue
            date_median = np.median(drug_scores[picked], axis=0)
            ax.scatter(
                [date_median[0]],
                [date_median[1]],
                s=36,
                marker=marker,
                facecolors="none",
                edgecolors=color,
                linewidths=1.1,
                zorder=4,
            )
    for name in short:
        date_medians = []
        for trial in TRIALS:
            picked = (renamed.to_numpy() == name) & (drug_kept["trial"].to_numpy() == trial)
            if np.any(picked):
                date_medians.append(np.median(drug_scores[picked], axis=0))
        if not date_medians:
            continue
        grand = np.mean(date_medians, axis=0)
        ax.scatter(
            [grand[0]],
            [grand[1]],
            s=110,
            color=drug_colors[short.index(name)],
            edgecolors=str(apc.charcoal),
            linewidths=0.9,
            zorder=5,
            label=name,
        )
        median_rows.append(
            {"experiment": "drug", "panel": "mean of trials", "condition": name, "PC1": grand[0], "PC2": grand[1]}
        )
    ax.set_xlabel(f"PC1 ({100 * drug_variance[0]:.0f}%)")
    ax.set_ylabel(f"PC2 ({100 * drug_variance[1]:.0f}%)")
    fig.legend(frameon=False, loc="outside right center")
    apc.mpl.style_plot(ax, monospaced_axes="both")
    _save_tall(FIGURES / "pca_drugs.png")
    pd.DataFrame(median_rows).to_csv(RESULTS / "cellpose_pca_medians.csv", index=False)

    loading_table = pd.DataFrame(
        {
            "feature": names,
            "PC1": loadings[0],
            "PC2": loadings[1],
            "alcalase_PC1_percent": 100 * variance_ratio[0],
            "alcalase_PC2_percent": 100 * variance_ratio[1],
        }
    )
    loading_table.to_csv(RESULTS / "cellpose_pca_loadings.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(width, height * 1.3), layout="constrained")
    y = np.arange(len(names))
    for ax, component, title in zip(axes, ("PC1", "PC2"), ("PC1 loadings", "PC2 loadings")):
        ax.barh(y, loading_table[component], color=str(apc.aegean), edgecolor=str(apc.charcoal), linewidth=0.4)
        ax.set_yticks(y, [FEATURE_LABELS.get(feature, feature) for feature in names])
        ax.set_xlabel("Loading")
        ax.set_title(title, loc="left", fontsize=plt.rcParams["figure.titlesize"] * 0.8)
        apc.mpl.style_plot(ax, monospaced_axes="x")
    _save_tall(FIGURES / "pca_loadings.png")


def _field_rows() -> pd.DataFrame:
    rows = []
    for path in sorted(CELLPOSE.rglob("*_measurements.csv")):
        group = path.relative_to(CELLPOSE).parts[0]
        if group not in COUNT_GROUPS:
            continue
        stem = path.name.removesuffix("_measurements.csv")
        parsed = _condition_from_stem(group, stem)
        if parsed is None:
            continue
        try:
            table = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            continue
        if table.empty or "area_um2" not in table.columns:
            continue
        kept = table[
            (table["touches_border"] == 0)
            & (table["area_um2"] >= MIN_AREA_UM2)
            & (table["area_um2"] <= MAX_AREA_UM2)
        ]
        if kept.empty:
            continue
        proto = (kept["aspect_ratio"] <= MAX_ASPECT) & (
            kept["circularity"] >= MIN_CIRCULARITY
        )
        rows.append(
            {
                **parsed,
                "figure_group": group,
                "field": stem,
                "n_objects": int(len(table)),
                "n_cells": int(len(kept)),
                "n_protoplast": int(proto.sum()),
                "protoplast_percent": 100.0 * float(proto.mean()),
                "median_aspect": float(kept["aspect_ratio"].median()),
                "median_circularity": float(kept["circularity"].median()),
            }
        )
    return pd.DataFrame(rows)


def _manual_alcalase() -> pd.DataFrame:
    prism = pd.read_csv(PRISM)
    minus = prism[
        (prism.source_file == "5_11_22_PtAlcalase.pzfx")
        & (prism.table == "SiMinus_Glass")
        & (prism.column == "Protoplast")
    ].copy()
    dose = {"SiMinus NT": "0", "SiMinus 0.3U": "0.3", "SiMinus 0.6U": "0.6", "SiMinus 1.0U": "1.0", "SiMinus 1.5U": "1.5"}
    minus["treatment"] = minus.row_title.map(dose)
    minus["silica"] = "minus"
    plus = prism[
        (prism.source_file == "5_11_22_PtAlcalase.pzfx") & (prism.table == "SiPlus")
    ].copy()
    # Four morphotype blocks of five doses. The last block is protoplast.
    plus = plus.iloc[-5:].copy()
    plus_dose = {"SiPlus NT": "0", "SiPlus 0.3 U": "0.3", "SiPlus 0.6 U": "0.6", "SiPlus 1.0 U": "1.0", "SiPlus 1.5 U": "1.5"}
    plus["treatment"] = plus.row_title.map(plus_dose)
    plus["silica"] = "plus"
    out = pd.concat([minus, plus], ignore_index=True)
    out["manual_percent"] = out["value"]
    return out[["silica", "treatment", "manual_percent"]]


def _save(path: Path, size: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    svg = path.with_suffix(".svg")
    apc.mpl.save_figure(str(path), size, filetypes=["png", "svg"], context="print")
    image = Image.open(path).convert("RGBA")
    flat = Image.new("RGB", image.size, (255, 255, 255))
    flat.paste(image, mask=image.split()[-1])
    flat.save(path, dpi=(300, 300))
    plt.close()
    if not svg.exists():
        return


def _points(ax, data: pd.DataFrame, xcol: str, order: list[str], color: str) -> None:
    positions = {name: index for index, name in enumerate(order)}
    for name, part in data.groupby(xcol):
        if name not in positions:
            continue
        xs = np.full(len(part), positions[name]) + np.linspace(-0.12, 0.12, len(part))
        ax.scatter(xs, part["protoplast_percent"], s=18, color=color, zorder=2, linewidths=0)
        ax.scatter(
            [positions[name]],
            [part["protoplast_percent"].mean()],
            s=46,
            marker="D",
            color=str(apc.charcoal),
            zorder=3,
        )


def plot_alcalase(fields: pd.DataFrame, manual: pd.DataFrame) -> None:
    part = fields[fields.experiment == "alcalase"].copy()
    order = ["0", "0.3", "0.6", "1.0", "1.5"]
    fig, axes = plt.subplots(1, 2, figsize=apc.mpl.get_figure_dimensions("full_wide"), sharey=True, layout="constrained")
    for ax, silica, title in zip(axes, ("minus", "plus"), ("Silica depleted", "Silica replete")):
        subset = part[part.silica == silica]
        _points(ax, subset, "treatment", order, str(apc.aegean))
        hand = manual[manual.silica == silica]
        xs = [order.index(dose) for dose in hand.treatment if dose in order]
        ys = [float(hand.loc[hand.treatment == dose, "manual_percent"].iloc[0]) for dose in order if dose in set(hand.treatment)]
        ax.scatter(xs, ys, s=36, marker="s", facecolors="none", edgecolors=str(apc.amber), linewidths=1.4, zorder=4)
        ax.set_xticks(range(len(order)), ["0", "0.3", "0.6", "1.0", "1.5"])
        ax.set_title(title, loc="left", fontsize=plt.rcParams["figure.titlesize"] * 0.8)
        apc.mpl.style_plot(ax, monospaced_axes="y", categorical_axes="x")
        ax.set_xlabel("Alcalase (U/mL)")
    axes[0].set_ylabel("Protoplast-like cells (%)")
    fig.legend(
        handles=[
            plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=str(apc.aegean), markersize=6, label="Cellpose field"),
            plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=str(apc.charcoal), markersize=6, label="Cellpose mean"),
            plt.Line2D([0], [0], marker="s", color="none", markeredgecolor=str(apc.amber), markerfacecolor="none", markersize=6, label="Hand count"),
        ],
        loc="outside right center",
        frameon=False,
    )
    _save(FIGURES / "alcalase_protoplast.png", "full_wide")


def _superplot(
    ax, frame: pd.DataFrame, order: list[str], ycol: str, xcol: str = "treatment", legend: bool = True, show_labels: bool = True
) -> None:
    """Fields as small points, each trial's mean beside them, and the mean of the trials."""
    offsets = np.linspace(-0.28, 0.28, len(TRIALS))
    labeled_dates = set()
    labeled_mean = False
    for trial, offset in zip(TRIALS, offsets):
        for index, name in enumerate(order):
            values = frame.loc[(frame["trial"] == trial) & (frame[xcol] == name), ycol].dropna()
            if values.empty:
                continue
            x = index + offset
            ax.scatter(
                np.full(len(values), x),
                values,
                s=16,
                color=TRIAL_COLORS[trial],
                linewidths=0,
                zorder=2,
                label=TRIAL_LABELS[trial] if legend and trial not in labeled_dates else None,
            )
            labeled_dates.add(trial)
            ax.scatter(
                [x],
                [float(values.mean())],
                s=46,
                color=TRIAL_COLORS[trial],
                edgecolors=str(apc.charcoal),
                linewidths=0.6,
                zorder=3,
            )
    for index, name in enumerate(order):
        date_means = []
        for trial in TRIALS:
            values = frame.loc[(frame["trial"] == trial) & (frame[xcol] == name), ycol].dropna()
            if len(values):
                date_means.append(float(values.mean()))
        if not date_means:
            continue
        ax.scatter(
            [index],
            [float(np.mean(date_means))],
            s=78,
            marker="D",
            color=str(apc.charcoal),
            zorder=4,
            label="Mean of trials" if legend and not labeled_mean else None,
        )
        labeled_mean = True
    labels = DRUG_LABELS[: len(order)] if list(order) == list(DRUG_ORDER) else list(order)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels if show_labels else [])


def _vertical_ticklabels(ax) -> None:
    for label in ax.get_xticklabels():
        if not label.get_text():
            continue
        label.set_rotation(90)
        label.set_ha("center")
        label.set_va("top")


def plot_drugs(fields: pd.DataFrame) -> None:
    part = fields[(fields.experiment == "drug") & (fields.strain == "UTEX646")].copy()
    part["treatment_label"] = part["treatment"]
    width, row_height = apc.mpl.get_figure_dimensions("full_wide")
    fig, axes = plt.subplots(2, 1, figsize=(width, row_height * 2.2), sharey=True, layout="constrained")
    for index, (ax, silica, title) in enumerate(
        zip(axes, ("plus", "minus"), ("Silica replete", "Silica depleted"))
    ):
        _superplot(ax, part[part.silica == silica], DRUG_ORDER, "protoplast_percent", legend=index == 0)
        ax.set_ylim(0, 80)
        ax.set_title(title, loc="left", fontsize=plt.rcParams["figure.titlesize"] * 0.8)
        apc.mpl.style_plot(ax, monospaced_axes="y", categorical_axes="x")
        _vertical_ticklabels(ax)
        ax.set_xlabel("Treatment" if index == 1 else "")
    axes[0].set_ylabel("Protoplast-like cells (%)")
    axes[1].set_ylabel("Protoplast-like cells (%)")
    fig.legend(frameon=False, loc="outside right center", title="Trial")
    _save_tall(FIGURES / "drug_protoplast.png")


def plot_drug_feature_superplots(cells: pd.DataFrame) -> None:
    drugs = cells[(cells.experiment == "drug") & (cells.strain == "UTEX646") & (cells.silica == "plus")]
    if drugs.empty:
        return
    field_medians = drugs.groupby(["trial", "treatment", "field"], as_index=False)[list(PCA_FEATURES)].median(numeric_only=True)
    for group_name, features in FEATURE_GROUPS.items():
        present = [feature for feature in features if feature in field_medians.columns]
        n_cols = 2
        feature_rows = int(np.ceil(len(present) / n_cols))
        width, row_height = apc.mpl.get_figure_dimensions("full_wide")
        fig = plt.figure(figsize=(width, row_height * 0.95 * feature_rows), layout="constrained")
        grid = fig.add_gridspec(feature_rows, n_cols + 1, width_ratios=[1, 1, 0.28])
        last_row_for_column = {}
        for index in range(len(present)):
            row, col = divmod(index, n_cols)
            last_row_for_column[col] = row
        axes = np.empty((feature_rows, n_cols), dtype=object)
        for index, feature in enumerate(present):
            row, col = divmod(index, n_cols)
            ax = fig.add_subplot(grid[row, col])
            axes[row, col] = ax
            _superplot(
                ax,
                field_medians,
                DRUG_ORDER,
                feature,
                legend=index == 0,
                show_labels=row == last_row_for_column[col],
            )
            ax.set_title(FEATURE_LABELS[feature], loc="left", fontsize=plt.rcParams["figure.titlesize"] * 0.62)
            apc.mpl.style_plot(ax, monospaced_axes="y", categorical_axes="x")
            _vertical_ticklabels(ax)
        legend_ax = fig.add_subplot(grid[:, -1])
        legend_ax.axis("off")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        legend_ax.legend(handles, labels, frameon=False, loc="center", title="Trial")
        _save_tall(FIGURES / f"drug_{group_name}.png")


def plot_silica(fields: pd.DataFrame) -> None:
    part = fields[fields.experiment == "silica"].copy()
    if part.empty:
        return
    order = ["untreated", "alcalase", "glycerol"]
    strains = ["UTEX646", "CCMP2560"]
    fig, axes = plt.subplots(1, 2, figsize=apc.mpl.get_figure_dimensions("full_wide"), sharey=True, layout="constrained")
    for ax, strain in zip(axes, strains):
        for offset, silica, color in ((-0.15, "plus", str(apc.aegean)), (0.15, "minus", str(apc.amber))):
            subset = part[(part.strain == strain) & (part.silica == silica)]
            xs, means = [], []
            for index, name in enumerate(order):
                values = subset.loc[subset.treatment == name, "protoplast_percent"]
                if values.empty:
                    continue
                jitter = np.linspace(-0.04, 0.04, len(values))
                ax.scatter(np.full(len(values), index + offset) + jitter, values, s=14, color=color, linewidths=0)
                xs.append(index + offset)
                means.append(float(values.mean()))
            ax.plot(xs, means, color=color, label="Silica replete" if silica == "plus" else "Silica depleted")
        ax.set_xticks(range(len(order)), ["Untreated", "Alcalase", "Glycerol"])
        ax.set_title(strain, loc="left", fontsize=plt.rcParams["figure.titlesize"] * 0.8)
        apc.mpl.style_plot(ax, monospaced_axes="y", categorical_axes="x")
    axes[0].set_ylabel("Protoplast-like cells (%)")
    axes[1].legend(frameon=False)
    _save(FIGURES / "silica_protoplast.png", "full_wide")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    manual = _manual_alcalase()
    manual.to_csv(RESULTS / "manual_alcalase_protoplast.csv", index=False)
    print(f"wrote {RESULTS / 'manual_alcalase_protoplast.csv'}")

    if not CELLPOSE.exists() or not any(CELLPOSE.rglob("*_measurements.csv")):
        print(
            f"No upstream Cellpose *_measurements.csv files found in {CELLPOSE}. "
            "Precomputed Cellpose tables are already committed in results/."
        )
        return
    FIGURES.mkdir(parents=True, exist_ok=True)
    fields = _field_rows()
    fields.to_csv(RESULTS / "cellpose_field_summary.csv", index=False)
    summary = (
        fields.groupby(["experiment", "trial", "strain", "silica", "treatment"], as_index=False)
        .agg(
            n_fields=("field", "size"),
            n_cells=("n_cells", "sum"),
            mean_percent=("protoplast_percent", "mean"),
            sd_percent=("protoplast_percent", "std"),
        )
    )
    summary.to_csv(RESULTS / "cellpose_condition_summary.csv", index=False)

    cells = _cell_rows()
    cells.drop(columns=["touches_border"], errors="ignore").to_csv(
        RESULTS / "cellpose_cell_features.csv", index=False
    )
    apc.mpl.setup()
    plot_alcalase(fields, manual)
    plot_silica(fields)
    plot_drugs(fields)
    plot_measured_features(cells)
    plot_pca(cells)
    print(f"cells {len(cells)}")
    print(f"fields {len(fields)}")
    print(summary.groupby("experiment").size().to_string())
    print("wrote", RESULTS / "cellpose_condition_summary.csv")


if __name__ == "__main__":
    main()
