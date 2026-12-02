"""Assign oval-like, fusiform-like, and triradiate cell morphotypes.

A cell is kept when it misses the image border, its minor axis is at least
2.2 µm, its area is at least 7.9 µm², and its thickness is at most 7.0 µm.
Seven shape descriptors are scaled with a StandardScaler fit on the 436
brightfield cells in data/shape/cell_clusters.csv. k-means (k=3, seed 0) places
each cell, then any cell with three radial arms is called triradiate and the
remaining cells keep their oval-like or fusiform-like cluster assignment.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from skimage.measure import regionprops
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phaeo_protoplast.shape import (  # noqa: E402
    FEATURES,
    MAX_THICKNESS_UM,
    MIN_WIDTH_UM,
    arm_count,
    thickness_px,
)

CELLPOSE = Path(os.environ.get("PHAEO_CELLPOSE_DIR", ROOT / "data" / "cellpose"))
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures" / "cellpose"
TRAINING = Path(
    os.environ.get(
        "PHAEO_CLUSTERS_CSV",
        ROOT / "data" / "shape" / "cell_clusters.csv",
    )
)
MIN_AREA_UM2 = 7.9

SHAPES = ("oval-like", "fusiform-like", "triradiate")


def _analysis():
    spec = importlib.util.spec_from_file_location(
        "cellpose_analysis", ROOT / "scripts" / "04_cellpose_analysis.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _classifier():
    """Scaler and k-means fit on the published brightfield cells."""
    train = pd.read_csv(TRAINING).rename(
        columns={
            "primary_solidity": "solidity",
            "primary_circularity": "circularity",
            "primary_aspect_ratio": "aspect_ratio",
            "primary_extent": "extent",
            "primary_eccentricity": "eccentricity",
        }
    )
    values = train[FEATURES].to_numpy(dtype=float)
    scaler = StandardScaler().fit(values)
    scaled = scaler.transform(values)
    model = KMeans(3, random_state=0, n_init=50).fit(scaled)
    train = train.copy()
    train["cluster"] = model.labels_
    medians = train.groupby("cluster")[FEATURES].median()
    triradiate = medians.solidity.idxmin()
    rest = medians.drop(index=triradiate)
    fusiform = rest.aspect_ratio.idxmax()
    oval = rest.drop(index=fusiform).index[0]
    names = {int(oval): "oval-like", int(fusiform): "fusiform-like", int(triradiate): "triradiate-like"}
    predicted = train.cluster.map(names)
    agreement = float((predicted == train.morphotype).mean())
    if agreement < 1:
        raise RuntimeError(f"Training labels disagree with a refit ({agreement:.3f})")
    return scaler, model, names


def _pixel_size(table: pd.DataFrame) -> float | None:
    if {"minor_axis_um", "axis_minor_length"} <= set(table.columns):
        ratio = table.minor_axis_um / table.axis_minor_length.replace(0, np.nan)
        ratio = ratio.replace([np.inf, -np.inf], np.nan).dropna()
        if len(ratio):
            return float(ratio.median())
    area_px = "area_px" if "area_px" in table.columns else "area" if "area" in table.columns else None
    if area_px and "area_um2" in table.columns:
        ratio = np.sqrt(table.area_um2 / table[area_px].replace(0, np.nan))
        ratio = ratio.replace([np.inf, -np.inf], np.nan).dropna()
        if len(ratio):
            return float(ratio.median())
    return None


def _classify_mask(mask: np.ndarray, scale: float, scaler, model, names) -> dict[str, int]:
    counts = {shape: 0 for shape in SHAPES}
    height, width = mask.shape
    rows = []
    for region in regionprops(mask):
        y0, x0, y1, x1 = region.bbox
        if y0 == 0 or x0 == 0 or y1 == height or x1 == width:
            continue
        minor = float(region.axis_minor_length)
        major = float(region.axis_major_length)
        area_um2 = float(region.area) * scale**2
        if area_um2 < MIN_AREA_UM2 or minor * scale < MIN_WIDTH_UM:
            continue
        crop = region.image
        if thickness_px(crop) * scale > MAX_THICKNESS_UM:
            continue
        perimeter = float(region.perimeter)
        arms = arm_count(crop)
        rows.append(
            [
                float(region.solidity),
                4 * np.pi * float(region.area) / (perimeter**2 + 1e-10),
                major / (minor + 1e-10),
                float(region.extent),
                float(region.eccentricity),
                float(region.feret_diameter_max) / float(region.equivalent_diameter_area),
                arms,
            ]
        )
    if not rows:
        return counts
    features = np.asarray(rows, dtype=float)
    clusters = model.predict(scaler.transform(features))
    for cluster, arms in zip(clusters, features[:, -1], strict=True):
        if int(arms) == 3:
            counts["triradiate"] += 1
        elif names[int(cluster)] == "fusiform-like":
            counts["fusiform-like"] += 1
        else:
            counts["oval-like"] += 1
    return counts


def _mask_path(csv_path: Path) -> Path | None:
    relative = csv_path.relative_to(CELLPOSE)
    name = relative.name.replace("_measurements.csv", "_mask.tif")
    candidate = CELLPOSE / relative.parent / name
    return candidate if candidate.exists() else None


def classify_fields(analysis, scaler, model, names) -> pd.DataFrame:
    rows = []
    skipped = {"no-scale": 0, "no-mask": 0, "empty": 0, "no-cells": 0}
    paths = sorted(CELLPOSE.rglob("*_measurements.csv"))
    for path in paths:
        group = path.relative_to(CELLPOSE).parts[0]
        if group not in analysis.COUNT_GROUPS:
            continue
        stem = path.name.removesuffix("_measurements.csv")
        parsed = analysis._condition_from_stem(group, stem)
        if parsed is None:
            continue
        try:
            table = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            skipped["empty"] += 1
            continue
        if table.empty:
            skipped["empty"] += 1
            continue
        scale = _pixel_size(table)
        if scale is None:
            skipped["no-scale"] += 1
            continue
        mask_path = _mask_path(path)
        if mask_path is None:
            skipped["no-mask"] += 1
            continue
        counts = _classify_mask(tifffile.imread(mask_path), scale, scaler, model, names)
        kept = sum(counts.values())
        if kept == 0:
            skipped["no-cells"] += 1
            continue
        rows.append(
            {
                **parsed,
                "figure_group": group,
                "field": stem,
                "n_cells": kept,
                **{f"n_{shape.split('-')[0]}": count for shape, count in counts.items()},
                **{f"{shape.split('-')[0]}_percent": 100.0 * count / kept for shape, count in counts.items()},
            }
        )
        if len(rows) % 25 == 0:
            print(f"scored {len(rows)} fields", flush=True)
    print("skipped", skipped)
    return pd.DataFrame(rows)


def _plot_drugs(analysis, fields: pd.DataFrame) -> None:
    import arcadia_pycolor as apc

    part = fields[(fields.experiment == "drug") & (fields.strain == "UTEX646")].copy()
    if part.empty:
        return
    metrics = (
        ("oval_percent", "Oval cells (%)"),
        ("fusiform_percent", "Fusiform cells (%)"),
        ("triradiate_percent", "Triradiate cells (%)"),
    )
    width, row_height = apc.mpl.get_figure_dimensions("full_wide")
    fig = plt.figure(figsize=(width, row_height * 1.15 * len(metrics)), layout="constrained")
    grid = fig.add_gridspec(len(metrics), 3, width_ratios=[1, 1, 0.28])
    silica_titles = (("plus", "Silica replete"), ("minus", "Silica depleted"))
    first = None
    for row, (column, ylabel) in enumerate(metrics):
        for col, (silica, title) in enumerate(silica_titles):
            ax = fig.add_subplot(grid[row, col])
            analysis._superplot(
                ax,
                part[part.silica == silica],
                analysis.DRUG_ORDER,
                column,
                legend=first is None,
                show_labels=row == len(metrics) - 1,
            )
            first = ax if first is None else first
            ax.set_ylim(0, 100)
            ax.set_title(
                f"{title}, {ylabel.removesuffix(' cells (%)').lower()}",
                loc="left",
                fontsize=plt.rcParams["figure.titlesize"] * 0.62,
            )
            ax.set_ylabel(ylabel if col == 0 else "")
            apc.mpl.style_plot(ax, monospaced_axes="y", categorical_axes="x")
            analysis._vertical_ticklabels(ax)
    legend_ax = fig.add_subplot(grid[:, -1])
    legend_ax.axis("off")
    handles, labels = first.get_legend_handles_labels()
    legend_ax.legend(handles, labels, frameon=False, loc="center", title="Trial")
    analysis._save_tall(FIGURES / "drug_morphotypes.png")


def _plot_alcalase(analysis, fields: pd.DataFrame) -> None:
    import arcadia_pycolor as apc

    part = fields[fields.experiment == "alcalase"].copy()
    if part.empty:
        return
    order = ["0", "0.3", "0.6", "1.0", "1.5"]
    metrics = (
        ("oval_percent", "Oval cells (%)"),
        ("fusiform_percent", "Fusiform cells (%)"),
        ("triradiate_percent", "Triradiate cells (%)"),
    )
    width, row_height = apc.mpl.get_figure_dimensions("full_wide")
    fig, axes = plt.subplots(
        len(metrics),
        2,
        figsize=(width, row_height * 0.9 * len(metrics)),
        sharey=True,
        layout="constrained",
    )
    for row, (column, ylabel) in enumerate(metrics):
        for col, (silica, title) in enumerate((("minus", "Silica depleted"), ("plus", "Silica replete"))):
            ax = axes[row, col]
            subset = part[part.silica == silica]
            analysis._points(ax, subset.assign(protoplast_percent=subset[column]), "treatment", order, str(apc.aegean))
            ax.set_xticks(range(len(order)), order)
            ax.set_ylim(0, 100)
            ax.set_title(title if row == 0 else "", loc="left", fontsize=plt.rcParams["figure.titlesize"] * 0.7)
            ax.set_ylabel(ylabel if col == 0 else "")
            if row == len(metrics) - 1:
                ax.set_xlabel("Alcalase (U/mL)")
            apc.mpl.style_plot(ax, monospaced_axes="y", categorical_axes="x")
    analysis._save_tall(FIGURES / "alcalase_morphotypes.png")


def main() -> None:
    if not CELLPOSE.exists() or not any(CELLPOSE.rglob("*_measurements.csv")):
        print(
            f"No upstream Cellpose masks/CSVs found in {CELLPOSE}. "
            "Precomputed morphotype table is already committed at results/cellpose_morphotype_fields.csv."
        )
        return
    analysis = _analysis()
    scaler, model, names = _classifier()
    fields = classify_fields(analysis, scaler, model, names)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "cellpose_morphotype_fields.csv"
    fields.to_csv(out, index=False)
    print(f"wrote {out} ({len(fields)} fields)")
    if fields.empty:
        return
    import arcadia_pycolor as apc

    apc.mpl.setup()
    _plot_drugs(analysis, fields)
    _plot_alcalase(analysis, fields)
    print(fields.groupby(["experiment", "silica"])[["oval_percent", "fusiform_percent", "triradiate_percent"]].mean().round(1))


if __name__ == "__main__":
    main()
