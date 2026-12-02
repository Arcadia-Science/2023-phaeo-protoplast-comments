"""Clickable heatmap of Cellpose shape versus drug, split by silica.

Each square is the percent difference from the matched DMSO dose. A field
contributes the median of one metric. The square is the median of those
field medians. Silica replete and silica depleted stay on one page and are
not pooled. DMSO columns are 0.

    python scripts/15_drug_feature_heatmap.py
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="mpl-phaeo-"))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

import arcadia_pycolor as apc

ROOT = Path(__file__).resolve().parents[1]
_CSV = ROOT / "results" / "cellpose_cell_features.csv"
_CSV_GZ = ROOT / "results" / "cellpose_cell_features.csv.gz"
TABLE = _CSV if _CSV.exists() else _CSV_GZ
FIGURES = ROOT / "figures" / "cellpose"
OUT = FIGURES / "drug_feature_heatmap.html"
FONT_DIR = Path(os.environ.get("PHAEO_FONT_DIR", Path.home() / "Library" / "Fonts"))
FONT_FILES = (
    "AtkinsonHyperlegibleNext-Regular.ttf",
    "AtkinsonHyperlegibleNext-Medium.ttf",
    "AtkinsonHyperlegibleNext-SemiBold.ttf",
    "AtkinsonHyperlegibleMono-Regular.ttf",
)

MU = "\u03bc"
MIN_FIELDS = 5
CELL_CAP = 80
SIZE_CAP = 40 * 1024 * 1024

# name in the CSV, short label, matched DMSO
TREATMENTS = (
    ("1% DMSO", "1% DMSO", "1% DMSO"),
    ("2.5% DMSO", "2.5% DMSO", "2.5% DMSO"),
    (f"10 {MU}M Lat B", "Lat B 10", "1% DMSO"),
    (f"25 {MU}M Lat B", "Lat B 25", "2.5% DMSO"),
    (f"100 {MU}M blebbistatin", "Bleb 100", "1% DMSO"),
    (f"250 {MU}M blebbistatin", "Bleb 250", "2.5% DMSO"),
    (f"100 {MU}M CK-666", "CK-666 100", "1% DMSO"),
    (f"250 {MU}M CK-666", "CK-666 250", "2.5% DMSO"),
    (f"100 {MU}M CK-689", "CK-689 100", "1% DMSO"),
    (f"250 {MU}M CK-689", "CK-689 250", "2.5% DMSO"),
    (f"100 {MU}M SMIFH2", "SMIFH2 100", "1% DMSO"),
    (f"250 {MU}M SMIFH2", "SMIFH2 250", "2.5% DMSO"),
    (f"1 {MU}M jasplakinolide", "Jasp 1", "1% DMSO"),
    (f"5 {MU}M jasplakinolide", "Jasp 5", "1% DMSO"),
    (f"10 {MU}M jasplakinolide", "Jasp 10", "1% DMSO"),
)

FEATURES = (
    ("area_um2", f"Area ({MU}m\u00b2)"),
    ("equivalent_diameter_um", f"Equivalent diameter ({MU}m)"),
    ("perimeter_um", f"Perimeter ({MU}m)"),
    ("major_axis_um", f"Major axis ({MU}m)"),
    ("minor_axis_um", f"Minor axis ({MU}m)"),
    ("eccentricity", "Eccentricity"),
    ("aspect_ratio", "Aspect ratio"),
    ("solidity", "Solidity"),
    ("extent", "Extent"),
    ("circularity", "Circularity"),
    ("feret_diameter_max_um", f"Maximum Feret diameter ({MU}m)"),
)

PANELS = (
    ("plus", "Silica replete"),
    ("minus", "Silica depleted"),
)

DATE_ORDER = ("6_9", "6_15")
TRIAL_LABELS = {
    "6_9": "Trial 1",
    "6_15": "Trial 2",
}
NOTE = (
    "Two heatmaps, silica replete and silica depleted, UTEX 646, Trials 1\u20132 (6/9 and 6/15/2022; 305 fields, 32,397 cells). "
    "Click a square. Lower doses, CK-666, CK-689, and jasplakinolide use 1%&nbsp;DMSO. "
    "Higher doses use 2.5%&nbsp;DMSO. The number is the percent difference from that matched dose. "
    "A star is a difference from matched DMSO. A dagger is CK-666 versus CK-689."
)
SAMPLE_NOTE = (
    " Each field on the plot shows at most 80 cells, spaced evenly through that field. "
    "The bold dot is still the median of every cell."
)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down. Adjusted values stay in the input order."""
    p = np.asarray(p_values, dtype=float)
    m = int(p.size)
    if m == 0:
        return []
    order = np.argsort(p, kind="mergesort")
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * float(p[idx])
        if val > 1.0:
            val = 1.0
        if val > running:
            running = val
        adjusted[idx] = running
    return [float(v) for v in adjusted]


def _mann_whitney_normal(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    """Asymptotic two-sided Mann-Whitney with tie correction, if SciPy is absent."""
    from collections import Counter

    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    n1 = int(a.size)
    n2 = int(b.size)
    statistic = 0.0
    for value in a:
        statistic += float(np.sum(value > b) + 0.5 * np.sum(value == b))
    n = n1 + n2
    if n1 == 0 or n2 == 0 or n < 2:
        return statistic, 1.0
    tie_term = sum(count ** 3 - count for count in Counter(np.concatenate([a, b]).tolist()).values())
    mean = n1 * n2 / 2.0
    variance = (n1 * n2 / 12.0) * ((n + 1) - tie_term / (n * (n - 1)))
    if variance <= 0:
        return statistic, 1.0
    z = (statistic - mean) / math.sqrt(variance)
    p_value = math.erfc(abs(z) / math.sqrt(2.0))
    return statistic, min(1.0, max(0.0, p_value))


def mann_whitney(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    """Two-sided Mann-Whitney on field medians. SciPy picks exact or asymptotic."""
    try:
        from scipy.stats import mannwhitneyu
    except ImportError:
        return _mann_whitney_normal(left, right)
    result = mannwhitneyu(
        np.asarray(left, dtype=float),
        np.asarray(right, dtype=float),
        alternative="two-sided",
        method="auto",
    )
    return float(result.statistic), float(result.pvalue)


def date_colors() -> dict[str, str]:
    return {
        "6_9": str(apc.aegean),
        "6_15": str(apc.seaweed),
    }


def install_fonts() -> None:
    dest = FIGURES / "fonts"
    dest.mkdir(parents=True, exist_ok=True)
    for name in FONT_FILES:
        src = FONT_DIR / name
        if src.exists():
            shutil.copyfile(src, dest / name)


def load_frame() -> pd.DataFrame:
    if not TABLE.exists():
        raise SystemExit(f"missing {TABLE}")
    columns = ["experiment", "strain", "silica", "treatment", "trial", "field"]
    columns += [key for key, _label in FEATURES]
    frame = pd.read_csv(TABLE, usecols=columns)
    frame = frame.loc[
        (frame["experiment"] == "drug")
        & (frame["strain"] == "UTEX646")
        & (frame["trial"].astype(str).isin(DATE_ORDER))
    ].copy()
    if frame.empty:
        raise SystemExit("no UTEX646 drug rows for Trials 1-2")
    frame["silica"] = frame["silica"].astype(str)
    frame["treatment"] = frame["treatment"].astype(str)
    frame["trial"] = frame["trial"].astype(str)
    frame["field"] = frame["field"].astype(str)
    silicas = set(frame["silica"])
    if silicas != {"plus", "minus"}:
        raise SystemExit(f"unexpected silica levels: {sorted(silicas)}")
    expected = {name for name, _label, _control in TREATMENTS}
    found = set(frame["treatment"])
    if found != expected:
        raise SystemExit(f"treatments differ from the drug list: extra {sorted(found - expected)} missing {sorted(expected - found)}")
    unknown_dates = sorted(set(frame["trial"]) - set(DATE_ORDER))
    if unknown_dates:
        raise SystemExit(f"unexpected imaging dates: {unknown_dates}")
    for key, _label in FEATURES:
        frame[key] = pd.to_numeric(frame[key], errors="coerce")
    return frame


def field_counts(frame: pd.DataFrame) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    grouped = frame.groupby(["silica", "treatment"], sort=False)
    for (silica, treatment), block in grouped:
        counts[(str(silica), str(treatment))] = int(block.groupby(["trial", "field"], sort=False).ngroups)
    return counts


def kept_treatments(counts: dict[tuple[str, str], int]) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Drop a treatment only when both silica levels have zero fields."""
    kept = []
    notes = []
    for name, label, control in TREATMENTS:
        present = {silica: counts.get((silica, name), 0) for silica, _title in PANELS}
        if all(n == 0 for n in present.values()):
            notes.append(f"{label}: column omitted, no fields at either silica level")
            continue
        kept.append((name, label, control))
        for silica, n in present.items():
            title = dict(PANELS)[silica]
            if n == 0:
                notes.append(f"{label} on {title}: column kept because the other silica level has fields, but this side has zero fields")
    return kept, notes


def rounded(values: np.ndarray, digits: int) -> list[float]:
    if values.size == 0:
        return []
    return [float(f"{value:.{digits}f}") for value in values]


def collect_fields(frame: pd.DataFrame, treatments: list[tuple[str, str, str]]):
    """One record per imaging field, per metric that field actually has."""
    colors = date_colors()
    names = [name for name, _label, _control in treatments]
    records: dict[tuple[str, str, str], list[dict]] = {}
    for silica, _title in PANELS:
        for name in names:
            block = frame.loc[(frame["silica"] == silica) & (frame["treatment"] == name)]
            grouped = block.groupby(["trial", "field"], sort=True)
            groups = [(str(trial), str(field), group) for (trial, field), group in grouped]
            for key, _label in FEATURES:
                rows = []
                for trial, field, group in groups:
                    values = group[key].to_numpy(dtype=float)
                    values = values[np.isfinite(values)]
                    if values.size == 0:
                        continue
                    rows.append(
                        {
                            "field": field,
                            "date": trial,
                            "color": colors[trial],
                            "median": float(np.median(values)),
                            "cells": rounded(values, 3),
                        }
                    )
                records[(silica, name, key)] = rows
    return records


def field_medians(rows: list[dict]) -> np.ndarray:
    if not rows:
        return np.asarray([], dtype=float)
    return np.asarray([row["median"] for row in rows], dtype=float)


def reference_median(rows: list[dict]) -> float:
    values = field_medians(rows)
    if values.size == 0:
        return float("nan")
    return float(np.median(values))


def percent_value(treatment: float, control: float) -> float | None:
    if not np.isfinite(control) or control == 0 or not np.isfinite(treatment):
        return None
    return 100.0 * (treatment - control) / control


def significance(records, treatments, silica: str) -> tuple[dict[tuple[int, int], float], list[str]]:
    """Holm family: every metric times every non-DMSO column on this silica panel."""
    tests = []
    skipped = []
    for row, (key, label) in enumerate(FEATURES):
        controls = {}
        for name, _short, control in treatments:
            if control == name:
                controls[name] = field_medians(records[(silica, name, key)])
        for col, (name, short, control) in enumerate(treatments):
            if control == name:
                continue
            sample = field_medians(records[(silica, name, key)])
            reference = controls[control]
            if sample.size < MIN_FIELDS or reference.size < MIN_FIELDS:
                skipped.append(
                    f"{dict(PANELS)[silica]}, {label}, {short}: not tested, {int(sample.size)} treatment fields and {int(reference.size)} matched DMSO fields"
                )
                continue
            control_median = float(np.median(reference))
            if not np.isfinite(control_median) or control_median == 0:
                skipped.append(f"{dict(PANELS)[silica]}, {label}, {short}: not tested, matched DMSO median is {control_median}")
                continue
            _statistic, raw = mann_whitney(sample, reference)
            tests.append((row, col, raw))
    adjusted = holm_adjust([raw for _row, _col, raw in tests])
    p_values: dict[tuple[int, int], float] = {}
    for (row, col, raw), p_adj in zip(tests, adjusted):
        if p_adj + 1e-9 < raw:
            raise SystemExit("Holm adjusted p is below the raw p")
        p_values[(row, col)] = float(p_adj)
    return p_values, skipped


def ck666_versus_ck689(records, treatments, silica: str) -> tuple[dict[tuple[int, int], dict], list[str]]:
    """Dose-matched tests, CK-666 versus CK-689 at 100 uM and 250 uM. Dagger only on CK-666."""
    pairs = (
        (f"100 {MU}M CK-666", f"100 {MU}M CK-689"),
        (f"250 {MU}M CK-666", f"250 {MU}M CK-689"),
    )
    names = [name for name, _label, _control in treatments]
    skipped = []
    tests = []
    for ck_name, partner in pairs:
        if ck_name not in names or partner not in names:
            skipped.append(f"{dict(PANELS)[silica]}: {ck_name} versus {partner} was not tested, a column is absent")
            continue
        col = names.index(ck_name)
        for row, (key, label) in enumerate(FEATURES):
            sample = field_medians(records[(silica, ck_name, key)])
            reference = field_medians(records[(silica, partner, key)])
            if sample.size < MIN_FIELDS or reference.size < MIN_FIELDS:
                skipped.append(
                    f"{dict(PANELS)[silica]}, {label}: no dagger, {ck_name} has {int(sample.size)} fields and {partner} has {int(reference.size)}"
                )
                continue
            statistic, raw = mann_whitney(sample, reference)
            treat = float(np.median(sample))
            ref = float(np.median(reference))
            tests.append(
                {
                    "row": row,
                    "col": col,
                    "ck689": partner,
                    "U": statistic,
                    "p_raw": raw,
                    "percent": None if not np.isfinite(ref) or ref == 0 else 100.0 * (treat - ref) / ref,
                }
            )
    adjusted = holm_adjust([item["p_raw"] for item in tests])
    by_rc: dict[tuple[int, int], dict] = {}
    for item, p_adj in zip(tests, adjusted):
        if p_adj + 1e-9 < item["p_raw"]:
            raise SystemExit("Holm adjusted p is below the raw p")
        item["p_adj"] = float(p_adj)
        by_rc[(item["row"], item["col"])] = item
    return by_rc, skipped


def color_limit(grid: np.ndarray) -> float:
    """Symmetric limit, a multiple of 5, so 0 stays the middle of the scale."""
    finite = grid[np.isfinite(grid)]
    if finite.size == 0:
        return 5.0
    peak = float(np.max(np.abs(finite)))
    if peak <= 0:
        return 5.0
    return float(np.ceil((peak - 1e-9) / 5.0) * 5.0)


def colorbar_ticks(limit: float) -> list[float]:
    for step in (5.0, 10.0, 20.0, 25.0, 50.0):
        count = limit / step
        if count <= 6 and abs(count - round(count)) < 1e-9:
            return [step * index for index in range(-int(round(count)), int(round(count)) + 1)]
    return [-limit, 0.0, limit]


def plain_integer(value: float) -> str:
    number = int(np.rint(value))
    if number < 0:
        return f"\u2212{abs(number)}"
    return str(number)


_CMAP = None


def color_hex(value: float, limit: float) -> str:
    global _CMAP
    if _CMAP is None:
        _CMAP = apc.gradients.red_blue.to_mpl_cmap().reversed()
    red, green, blue, _alpha = _CMAP((value + limit) / (2.0 * limit))
    return f"#{int(red * 255):02x}{int(green * 255):02x}{int(blue * 255):02x}"


def text_hex(background: str) -> str:
    red = int(background[1:3], 16) / 255
    green = int(background[3:5], 16) / 255
    blue = int(background[5:7], 16) / 255

    def channel(value: float) -> float:
        if value <= 0.04045:
            return value / 12.92
        return ((value + 0.055) / 1.055) ** 2.4

    luminance = 0.2126 * channel(red) + 0.7152 * channel(green) + 0.0722 * channel(blue)
    return "#ffffff" if luminance < 0.45 else "#484B50"


def even_sample(values: list[float], k: int = CELL_CAP) -> list[float]:
    n = len(values)
    if n <= k:
        return values
    indexes = np.unique(np.rint(np.linspace(0, n - 1, num=k)).astype(int))
    return [values[int(index)] for index in indexes]


def build_panels(records, treatments):
    grids = []
    panel_payloads = []
    skipped = []
    for silica, title in PANELS:
        dmso_p, dmso_skips = significance(records, treatments, silica)
        ck_by_rc, ck_skips = ck666_versus_ck689(records, treatments, silica)
        skipped.extend(dmso_skips)
        skipped.extend(ck_skips)
        grid = np.full((len(FEATURES), len(treatments)), np.nan)
        cells = []
        ck_partners = {
            f"100 {MU}M CK-666": f"100 {MU}M CK-689",
            f"250 {MU}M CK-666": f"250 {MU}M CK-689",
        }
        present_names = {item[0] for item in treatments}
        for row, (key, _label) in enumerate(FEATURES):
            references = {}
            for name, _short, control in treatments:
                if control == name:
                    references[name] = reference_median(records[(silica, name, key)])
            for col, (name, _short, control) in enumerate(treatments):
                is_control = control == name
                treat_rows = records[(silica, name, key)]
                if is_control:
                    value = 0.0
                    blank = False
                else:
                    value = percent_value(reference_median(treat_rows), references[control])
                    blank = value is None
                if value is not None:
                    grid[row, col] = value
                p_adj = None if is_control or blank else dmso_p.get((row, col))
                star = bool(p_adj is not None and p_adj < 0.05)
                ck = ck_by_rc.get((row, col))
                tested_ck = ck is not None and not blank
                partner = ck_partners.get(name)
                show_ck = (not blank) and partner is not None and partner in present_names
                cells.append(
                    {
                        "silica": silica,
                        "row": row,
                        "col": col,
                        "metric": key,
                        "treatment": name,
                        "control": control,
                        "percent": None if blank else float(f"{value:.1f}"),
                        "pAdj": p_adj,
                        "star": star,
                        "ck": bool(tested_ck and ck["p_adj"] < 0.05),
                        "ckControl": partner if show_ck else None,
                        "ckPercent": None if not tested_ck or ck["percent"] is None else float(f"{ck['percent']:.1f}"),
                        "ckP": ck["p_adj"] if tested_ck else None,
                        "isControl": is_control,
                        "blank": blank,
                    }
                )
        grids.append(grid)
        panel_payloads.append(
            {
                "id": silica,
                "title": title,
                "treatments": [
                    {"name": name, "label": label, "control": control} for name, label, control in treatments
                ],
                "cells": cells,
            }
        )
    return panel_payloads, grids, skipped


def paint(panels, limit: float) -> None:
    for panel in panels:
        for cell in panel["cells"]:
            if cell["blank"]:
                background = "#e6e6e6"
            else:
                background = color_hex(float(cell["percent"]), limit)
            cell["bg"] = background
            cell["fg"] = text_hex(background)


def series_payload(records, treatments) -> dict[str, list[dict]]:
    series = {}
    for silica, _title in PANELS:
        for name, _label, _control in treatments:
            for key, _metric in FEATURES:
                rows = []
                for source in records[(silica, name, key)]:
                    rows.append(
                        {
                            "field": source["field"],
                            "date": source["date"],
                            "color": source["color"],
                            "median": float(f"{source['median']:.3f}"),
                            "cells": source["cells"],
                        }
                    )
                series[f"{silica}|{name}|{key}"] = rows
    return series


def shrink_series(series: dict[str, list[dict]]) -> int:
    changed = 0
    for rows in series.values():
        for row in rows:
            if len(row["cells"]) > CELL_CAP:
                row["cells"] = even_sample(row["cells"], CELL_CAP)
                changed += 1
    return changed


def payload_json(payload: dict) -> str:
    blob = json.dumps(payload, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    return blob.replace("<", "\\u003c")


def colorbar_stops(limit: float) -> list[str]:
    """Low (blue) at 0%, which the page paints at the bottom of the bar."""
    steps = 32
    stops = []
    for index in range(steps):
        value = -limit + (2.0 * limit) * index / (steps - 1)
        percent = 100.0 * index / (steps - 1)
        stops.append(f"{color_hex(value, limit)} {percent:.2f}%")
    return stops


def assemble(records, treatments) -> tuple[dict, list[str]]:
    panels, grids, skipped = build_panels(records, treatments)
    stacked = np.concatenate([grid.ravel() for grid in grids])
    limit = color_limit(stacked)
    paint(panels, limit)
    body = {
        "metrics": [{"key": key, "label": label} for key, label in FEATURES],
        "panels": panels,
        "series": series_payload(records, treatments),
        "limit": limit,
        "ticks": [plain_integer(tick) for tick in colorbar_ticks(limit)],
        "tickValues": [float(tick) for tick in colorbar_ticks(limit)],
        "stops": colorbar_stops(limit),
        "dates": [
            {"date": date, "label": TRIAL_LABELS[date], "color": date_colors()[date]} for date in DATE_ORDER
        ],
        "source": str(TABLE.relative_to(ROOT)),
        "subsampled": False,
    }
    return body, skipped


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Cell shape relative to matched DMSO</title>
<style>
  @font-face { font-family: "Atkinson Hyperlegible Next"; src: url("fonts/AtkinsonHyperlegibleNext-Regular.ttf") format("truetype"); font-weight: 400; font-style: normal; }
  @font-face { font-family: "Atkinson Hyperlegible Next"; src: url("fonts/AtkinsonHyperlegibleNext-Medium.ttf") format("truetype"); font-weight: 500; font-style: normal; }
  @font-face { font-family: "Atkinson Hyperlegible Next"; src: url("fonts/AtkinsonHyperlegibleNext-SemiBold.ttf") format("truetype"); font-weight: 600; font-style: normal; }
  @font-face { font-family: "Atkinson Hyperlegible Mono"; src: url("fonts/AtkinsonHyperlegibleMono-Regular.ttf") format("truetype"); font-weight: 400; font-style: normal; }
  :root { color: #484B50; background: #fff; font-family: "Atkinson Hyperlegible Next", sans-serif; font-size: 15px; }
  body { margin: 28px 32px 48px; }
  h1 { font-size: 17px; font-weight: 600; margin: 0 0 8px; color: #484B50; }
  h2.heatmap-title { font-size: 16px; font-weight: 600; margin: 18px 0 8px; color: #484B50; }
  p.note { margin: 0 0 12px; max-width: 54em; line-height: 1.4; }
  ul.marks { list-style: none; margin: 0 0 16px; padding: 10px 12px; border: 1px solid #09090A; display: inline-block; }
  ul.marks li { display: flex; gap: 10px; align-items: baseline; margin: 0; line-height: 1.45; }
  ul.marks li + li { margin-top: 2px; }
  ul.marks .mark { width: 1em; flex: none; text-align: center; font-family: "Atkinson Hyperlegible Mono", monospace; color: #09090A; }
  table { border-collapse: separate; border-spacing: 2px; margin: 0 0 8px; }
  th.metric { text-align: right; font-weight: 500; font-size: 15px; padding: 0 10px 0 0; white-space: nowrap; color: #09090A; }
  th.drug { width: 48px; height: 168px; padding: 0; font-weight: 500; font-size: 12px; color: #09090A; }
  th.drug .lab { height: 100%; display: flex; align-items: flex-end; justify-content: center; }
  th.drug .lab span { writing-mode: vertical-rl; transform: rotate(180deg); white-space: nowrap; line-height: 1; margin-bottom: 8px; }
  td.cell { width: 48px; height: 34px; text-align: center; font-family: "Atkinson Hyperlegible Mono", monospace; font-size: 11px; cursor: pointer; }
  td.cell.selected { outline: 2px solid #09090A; outline-offset: 1px; }
  td.cell.control, td.cell.blank { cursor: default; }
  td.scale { padding: 0 0 0 12px; vertical-align: top; }
  .scale-row { display: flex; align-items: center; gap: 8px; }
  .gradient { width: 12px; flex: none; }
  .ticks { position: relative; width: 42px; flex: none; }
  .tick { position: absolute; left: 0; transform: translateY(-50%); font-family: "Atkinson Hyperlegible Mono", monospace; font-size: 12px; color: #09090A; }
  .cbar-name { writing-mode: vertical-rl; transform: rotate(180deg); font-size: 12px; font-weight: 500; color: #09090A; white-space: nowrap; }
  .panel { position: fixed; top: 72px; right: 24px; width: min(640px, calc(100vw - 48px)); max-height: calc(100vh - 96px); overflow: auto; background: #fff; border: 1px solid #09090A; z-index: 5; display: none; box-shadow: 0 8px 24px rgba(9, 9, 10, 0.12); }
  .panel.open { display: block; }
  .panel header { display: flex; align-items: center; gap: 8px; padding: 8px 12px; cursor: grab; background: #fff; border-bottom: 1px solid #09090A; user-select: none; }
  .panel header strong { flex: 1; font-size: 15px; font-weight: 600; color: #484B50; }
  .panel header button { font: inherit; font-size: 13px; border: 1px solid #09090A; background: #fff; padding: 2px 8px; cursor: pointer; color: #09090A; }
  .panel .body { padding: 14px 16px 18px; }
  .panel h2 { font-size: 17px; font-weight: 600; margin: 0 0 6px; color: #484B50; }
  .panel .sub, .panel .stats { margin: 0 0 4px; color: #484B50; line-height: 1.4; }
  .panel .stats { color: #09090A; }
  svg.plot { width: 100%; height: auto; display: block; margin: 8px 0 4px; }
  .swatches { display: flex; gap: 18px; margin: 8px 0; font-size: 14px; color: #09090A; }
  .swatches span { display: inline-flex; align-items: center; gap: 6px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
  .dot.faint { background: rgba(72, 75, 80, 0.35); }
  .dot.bold { width: 12px; height: 12px; background: #484B50; box-shadow: 0 0 0 1.5px #fff, 0 0 0 2.5px #09090A; }
  .keys { display: flex; gap: 18px; align-items: flex-start; }
  .keyname { font-weight: 500; font-size: 13px; margin: 0 0 4px; color: #09090A; }
  .keycol ul { list-style: none; margin: 0; padding: 0; }
  .keycol li { display: flex; align-items: center; gap: 6px; font-family: "Atkinson Hyperlegible Mono", monospace; font-size: 12px; line-height: 1.45; color: #09090A; }
  .keycol i { width: 8px; height: 8px; border-radius: 50%; flex: none; }
  .keynote { margin: 8px 0 0; font-size: 13px; line-height: 1.35; }
  em { font-style: italic; }
</style>
</head>
<body>
<h1>Cell shape relative to matched DMSO</h1>
<p class="note">__NOTE__</p>
<ul class="marks">
  <li><span class="mark">*</span><span>Differs from the matched DMSO dose. Holm-adjusted <em>p</em>&nbsp;&lt;&nbsp;0.05.</span></li>
  <li><span class="mark">†</span><span>CK-666 differs from CK-689 at the same dose. Holm-adjusted <em>p</em>&nbsp;&lt;&nbsp;0.05.</span></li>
</ul>
<div id="heat"></div>
<div class="panel" id="panel">
  <header id="handle"><strong>Cell detail</strong><button type="button" id="close">Close</button></header>
  <div class="body" id="panel-body"></div>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
const data = JSON.parse(document.getElementById("data").textContent);

function heat() {
  const root = document.getElementById("heat");
  data.panels.forEach(panel => {
    const title = document.createElement("h2");
    title.className = "heatmap-title";
    title.textContent = panel.title;
    root.appendChild(title);
    root.appendChild(heatmapTable(panel));
  });
}

function heatmapTable(panel) {
  const byKey = new Map(panel.cells.map(cell => [`${cell.row},${cell.col}`, cell]));
  const table = document.createElement("table");
  const head = document.createElement("tr");
  head.appendChild(document.createElement("th"));
  for (const treatment of panel.treatments) {
    const th = document.createElement("th");
    th.className = "drug";
    const lab = document.createElement("div");
    lab.className = "lab";
    const span = document.createElement("span");
    span.textContent = treatment.label;
    lab.appendChild(span);
    th.appendChild(lab);
    head.appendChild(th);
  }
  head.appendChild(document.createElement("th"));
  table.appendChild(head);
  data.metrics.forEach((metric, row) => {
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.className = "metric";
    th.textContent = metric.label;
    tr.appendChild(th);
    panel.treatments.forEach((_, col) => {
      const cell = byKey.get(`${row},${col}`);
      const td = document.createElement("td");
      td.className = "cell" + (cell.isControl ? " control" : "") + (cell.blank ? " blank" : "");
      td.style.background = cell.bg;
      td.style.color = cell.fg;
      td.textContent = cellText(cell);
      td.dataset.row = row;
      td.dataset.col = col;
      td.dataset.silica = panel.id;
      if (!cell.isControl && !cell.blank) td.addEventListener("click", () => select(cell, td));
      tr.appendChild(td);
    });
    if (row === 0) tr.appendChild(scaleCell());
    table.appendChild(tr);
  });
  return table;
}

function cellText(cell) {
  if (cell.blank) return "";
  return format(cell.percent) + (cell.star ? "*" : "") + (cell.ck ? "†" : "");
}

function scaleCell() {
  const rowH = 34;
  const gap = 2;
  const barH = data.metrics.length * rowH + (data.metrics.length - 1) * gap;
  const td = document.createElement("td");
  td.className = "scale";
  td.rowSpan = data.metrics.length;
  const row = document.createElement("div");
  row.className = "scale-row";
  row.style.height = barH + "px";
  const bar = document.createElement("div");
  bar.className = "gradient";
  bar.style.height = barH + "px";
  bar.style.background = "linear-gradient(to top, " + data.stops.join(", ") + ")";
  const ticks = document.createElement("div");
  ticks.className = "ticks";
  ticks.style.height = barH + "px";
  data.tickValues.forEach((value, index) => {
    const tick = document.createElement("div");
    tick.className = "tick";
    tick.style.top = ((data.limit - value) / (2 * data.limit) * 100) + "%";
    tick.textContent = data.ticks[index];
    ticks.appendChild(tick);
  });
  const name = document.createElement("div");
  name.className = "cbar-name";
  name.textContent = "Percent difference from matched DMSO";
  row.appendChild(bar);
  row.appendChild(ticks);
  row.appendChild(name);
  td.appendChild(row);
  return td;
}

function format(value) {
  if (value === null || value === undefined) return "";
  const rounded = Math.round(value);
  if (rounded === 0) return "0";
  return rounded > 0 ? "+" + rounded : "\u2212" + Math.abs(rounded);
}

function select(cell, td) {
  document.querySelectorAll("td.cell.selected").forEach(node => node.classList.remove("selected"));
  td.classList.add("selected");
  document.getElementById("panel").classList.add("open");
  draw(cell);
}

function clearPanel() {
  document.getElementById("panel").classList.remove("open");
  document.querySelectorAll("td.cell.selected").forEach(node => node.classList.remove("selected"));
}

function seriesFor(silica, condition, metric) {
  return data.series[silica + "|" + condition + "|" + metric] || [];
}

function pPhrase(p) {
  if (p === null || p === undefined) return null;
  if (p < 0.001) return "<em>p</em>\u00a0&lt;\u00a00.001";
  const digits = p >= 0.9995 ? "1.000" : p.toFixed(3);
  return "<em>p</em>\u00a0=\u00a0" + digits;
}

function pPlain(p) {
  if (p === null || p === undefined) return ["not tested", ""];
  if (p < 0.001) return ["\u00a0<\u00a00.001", "p"];
  const digits = p >= 0.9995 ? "1.000" : p.toFixed(3);
  return ["\u00a0=\u00a0" + digits, "p"];
}

function statLine(el, x, y, sans, p, versus) {
  const [tail, symbol] = pPlain(p);
  const text = el("text", {x, y, "text-anchor": "middle", "font-size": 14, "font-family": sans, fill: "#000"});
  el("tspan", {}, text).textContent = "Holm-adjusted ";
  if (symbol) el("tspan", {"font-style": "italic"}, text).textContent = symbol;
  el("tspan", {}, text).textContent = (symbol ? tail : " " + tail) + " versus " + versus;
}

function tickLabel(value) {
  const abs = Math.abs(value);
  const digits = abs >= 100 || Math.abs(value - Math.round(value)) < 1e-6 ? 0 : abs >= 10 ? 1 : 2;
  const rounded = digits === 0 ? Math.round(value) : value;
  const text = digits === 0 ? String(rounded) : value.toFixed(digits);
  return text.startsWith("-") ? "\u2212" + text.slice(1) : text;
}

function niceStep(rough) {
  const pow = Math.pow(10, Math.floor(Math.log10(rough)));
  const fraction = rough / pow;
  const nice = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 5 ? 5 : 10;
  return nice * pow;
}

function niceTicks(lo, hi) {
  const step = niceStep((hi - lo) / 4);
  const start = Math.ceil((lo - step * 1e-6) / step) * step;
  const ticks = [];
  for (let value = start; value <= hi + step * 1e-6; value += step) ticks.push(value);
  return ticks.length ? ticks : [lo, hi];
}

function panelTitle(id) {
  const found = data.panels.find(panel => panel.id === id);
  return found ? found.title : id;
}

function draw(cell) {
  const metric = data.metrics[cell.row];
  const treatment = seriesFor(cell.silica, cell.treatment, cell.metric);
  const control = seriesFor(cell.silica, cell.control, cell.metric);
  const panel = document.getElementById("panel-body");
  document.querySelector("#handle strong").textContent = metric.label;
  const dmso = pPhrase(cell.pAdj);
  const dmsoLine = dmso
    ? `Holm-adjusted ${dmso} versus ${labelOf(cell.control)}.`
    : `Not tested versus ${labelOf(cell.control)}. Fewer than five fields.`;
  const ckLine = ckSentence(cell);
  panel.innerHTML = `<h2>${metric.label}</h2><p class="sub">${panelTitle(cell.silica)}. ${labelOf(cell.treatment)} is ${format(cell.percent)}% relative to ${labelOf(cell.control)}.</p><p class="stats">${dmsoLine}</p>${ckLine}<svg class="plot" viewBox="0 0 720 500"></svg><div id="legend"></div>`;
  const svg = panel.querySelector("svg");
  const extra = cell.ckControl ? seriesFor(cell.silica, cell.ckControl, cell.metric) : [];
  const values = treatment.concat(control, extra).flatMap(field => {
    if (field.cells && field.cells.length) return field.cells;
    return [field.median];
  });
  if (!values.length) return;
  let lo = values[0];
  let hi = values[0];
  for (const value of values) {
    if (value < lo) lo = value;
    if (value > hi) hi = value;
  }
  const pad = (hi - lo) * 0.08 || 1;
  const y0 = lo - pad;
  const y1 = hi + pad;
  const left = 86, right = 18, top = 12, bottom = cell.ckControl ? 118 : 96;
  const width = 720, height = 500;
  const plotW = width - left - right;
  const plotH = height - top - bottom;
  const y = value => top + (y1 - value) / (y1 - y0) * plotH;
  const ns = "http://www.w3.org/2000/svg";
  const sans = "Atkinson Hyperlegible Next, sans-serif";
  const mono = "Atkinson Hyperlegible Mono, monospace";
  function el(name, attrs, parent) {
    const node = document.createElementNS(ns, name);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    (parent || svg).appendChild(node);
    return node;
  }
  el("line", {x1: left, y1: top, x2: left, y2: top + plotH, stroke: "#000", "stroke-width": 1.5});
  el("line", {x1: left, y1: top + plotH, x2: left + plotW, y2: top + plotH, stroke: "#000", "stroke-width": 1.5});
  for (const value of niceTicks(y0, y1)) {
    const yy = y(value);
    el("line", {x1: left - 6, y1: yy, x2: left, y2: yy, stroke: "#000", "stroke-width": 1.5});
    const text = el("text", {x: left - 10, y: yy, "text-anchor": "end", "dominant-baseline": "middle", "font-size": 14.5, "font-family": mono, fill: "#000"});
    text.textContent = tickLabel(value);
  }
  const slots = cell.ckControl ? [0.18, 0.50, 0.82] : [0.32, 0.68];
  const groups = [
    {name: cell.control, fields: control, x: left + plotW * slots[0]},
    {name: cell.treatment, fields: treatment, x: left + plotW * slots[slots.length - 1]}
  ];
  if (cell.ckControl) {
    groups.splice(1, 0, {name: cell.ckControl, fields: extra, x: left + plotW * slots[1]});
  }
  groups.forEach(group => {
    group.fields.forEach(field => {
      const color = field.color || "#484B50";
      const span = 42;
      (field.cells || []).forEach((value, cellIndex) => {
        const jitter = ((cellIndex * 37) % 100) / 100 - 0.5;
        el("circle", {cx: group.x + jitter * span, cy: y(value), r: 3.2, fill: color, "fill-opacity": 0.28});
      });
      el("circle", {cx: group.x, cy: y(field.median), r: 6.2, fill: color, stroke: "#fff", "stroke-width": 1.6});
    });
    const text = el("text", {x: group.x, y: top + plotH + 26, "text-anchor": "middle", "font-size": 14, "font-family": sans, "font-weight": 500, fill: "#000"});
    text.textContent = labelOf(group.name);
  });
  const ylab = el("text", {x: 18, y: top + plotH / 2, "text-anchor": "middle", "font-size": 15, "font-family": sans, "font-weight": 500, fill: "#000", transform: `rotate(-90 18 ${top + plotH / 2})`});
  ylab.textContent = metric.label;
  const pY = top + plotH + 52;
  statLine(el, left + plotW / 2, pY, sans, cell.pAdj, labelOf(cell.control));
  if (cell.ckControl) statLine(el, left + plotW / 2, pY + 20, sans, cell.ckP, labelOf(cell.ckControl));
  document.getElementById("legend").innerHTML = colorLegend(groups);
}

function ckSentence(cell) {
  if (!cell.ckControl) return "";
  if (cell.ckP === null || cell.ckP === undefined) {
    return `<p class="stats">Not tested versus ${labelOf(cell.ckControl)}. Fewer than five fields.</p>`;
  }
  return `<p class="stats">Holm-adjusted ${pPhrase(cell.ckP)} versus ${labelOf(cell.ckControl)}.</p>`;
}

function dateLabel(date) {
  const found = (data.dates || []).find(item => item.date === date);
  if (found && found.label) return found.label;
  return String(date).replace("_", "/");
}

function colorLegend(groups) {
  const symbols = `<div class="swatches"><span><i class="dot faint"></i>Cell</span><span><i class="dot bold"></i>Field median</span></div>`;
  const seen = new Map();
  groups.forEach(group => {
    group.fields.forEach(field => {
      if (field.date && !seen.has(field.date)) seen.set(field.date, field.color);
    });
  });
  const order = ["6_9", "6_15"];
  const dates = [...seen.keys()].sort((a, b) => {
    const ia = order.indexOf(a);
    const ib = order.indexOf(b);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
  });
  const items = dates.map(date => `<li><i style="background:${seen.get(date)}"></i>${dateLabel(date)}</li>`).join("");
  return symbols + `<div class="keys"><div class="keycol"><div class="keyname">Trial</div><ul>${items}</ul></div></div><p class="keynote">Each color is one experimental trial, not a well.</p>`;
}

function labelOf(name) {
  for (const panel of data.panels) {
    const found = panel.treatments.find(item => item.name === name);
    if (found) return found.label;
  }
  return name;
}

function dragPanel() {
  const panel = document.getElementById("panel");
  const handle = document.getElementById("handle");
  let dx = 0, dy = 0, active = false;
  handle.addEventListener("pointerdown", event => {
    if (event.target.closest("button")) return;
    active = true;
    handle.setPointerCapture(event.pointerId);
    const rect = panel.getBoundingClientRect();
    dx = event.clientX - rect.left;
    dy = event.clientY - rect.top;
    panel.style.right = "auto";
    panel.style.left = rect.left + "px";
    panel.style.top = rect.top + "px";
  });
  handle.addEventListener("pointermove", event => {
    if (!active) return;
    panel.style.left = (event.clientX - dx) + "px";
    panel.style.top = (event.clientY - dy) + "px";
  });
  handle.addEventListener("pointerup", () => { active = false; });
  document.getElementById("close").addEventListener("click", clearPanel);
  document.addEventListener("keydown", event => { if (event.key === "Escape") clearPanel(); });
}

heat();
dragPanel();
</script>
</body>
</html>
"""


def write_html(payload: dict, note: str) -> None:
    document = HTML.replace("__NOTE__", note).replace("__DATA__", payload_json(payload))
    OUT.write_text(document, encoding="utf-8")


def verify(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if "\u00b5" in text:
        raise SystemExit("heatmap html contains a micro sign; use Greek mu")
    if MU not in text:
        raise SystemExit("heatmap html is missing Greek mu")
    marker = '<script id="data" type="application/json">'
    start = text.index(marker) + len(marker)
    end = text.index("</script>", start)
    payload = json.loads(text[start:end])
    if len(payload["metrics"]) != 11:
        raise SystemExit(f"expected 11 metrics, found {len(payload['metrics'])}")
    if [item["key"] for item in payload["metrics"]] != [key for key, _label in FEATURES]:
        raise SystemExit("metric rows are out of order")
    if [panel["id"] for panel in payload["panels"]] != ["plus", "minus"]:
        raise SystemExit("panels are not silica replete then silica depleted")
    for panel in payload["panels"]:
        n_treat = len(panel["treatments"])
        if len(panel["cells"]) != 11 * n_treat:
            raise SystemExit(f"{panel['title']} has {len(panel['cells'])} squares, expected {11 * n_treat}")
        rows = {cell["row"] for cell in panel["cells"]}
        if rows != set(range(11)):
            raise SystemExit(f"{panel['title']} is missing a metric row")
        for cell in panel["cells"]:
            key = f"{cell['silica']}|{cell['treatment']}|{cell['metric']}"
            if key not in payload["series"]:
                raise SystemExit(f"missing series {key}")
            if cell["isControl"] and cell["percent"] != 0:
                raise SystemExit(f"DMSO square is not 0: {key}")
    return payload


def main() -> None:
    install_fonts()
    frame = load_frame()
    counts = field_counts(frame)
    treatments, column_notes = kept_treatments(counts)
    if len(treatments) < 2:
        raise SystemExit("not enough treatments to draw a heatmap")
    print("collecting field medians", flush=True)
    records = collect_fields(frame, treatments)
    payload, skipped = assemble(records, treatments)
    note = NOTE
    document_size = len(HTML.encode("utf-8")) + len(payload_json(payload).encode("utf-8"))
    if document_size > SIZE_CAP:
        shrunk = shrink_series(payload["series"])
        payload["subsampled"] = True
        note = NOTE + SAMPLE_NOTE
        print(f"subsampled {shrunk} fields to {CELL_CAP} cells", flush=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    write_html(payload, note)
    checked = verify(OUT)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    print(f"limit {payload['limit']}")
    print(f"subsampled {payload['subsampled']}")
    for panel in checked["panels"]:
        stars = sum(1 for cell in panel["cells"] if cell["star"])
        daggers = sum(1 for cell in panel["cells"] if cell["ck"])
        blanks = sum(1 for cell in panel["cells"] if cell["blank"])
        labels = [item["label"] for item in panel["treatments"]]
        print(f"{panel['title']}: metrics {len(checked['metrics'])} treatments {len(labels)} stars {stars} daggers {daggers} blank {blanks}")
        print("  columns: " + ", ".join(labels))
    if column_notes:
        print("columns")
        for line in column_notes:
            print(f"  {line}")
    else:
        print("dropped treatments: none")
    print("dropped metrics: none")
    if skipped:
        print("untested")
        for line in skipped:
            print(f"  {line}")
    else:
        print("untested squares: none")


if __name__ == "__main__":
    main()
