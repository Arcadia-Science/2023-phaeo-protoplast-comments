"""Static Arcadia-styled heatmap of Cellpose shape features across the drug screen.

Computes the exact within-field median percent differences from dose-matched
DMSO (1% or 2.5%) and Holm-adjusted Mann-Whitney U tests as
scripts/15_drug_feature_heatmap.py, and writes print-ready PNG + SVG files
for publication embedding.

    python scripts/16_plot_drug_heatmap_static.py
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["SOURCE_DATE_EPOCH"] = "1794355200"

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFont

import arcadia_pycolor as apc

OUT_PNG = ROOT / "figures" / "cellpose" / "drug_feature_heatmap.png"
FONT_DIR = Path(os.environ.get("PHAEO_FONT_DIR", Path.home() / "Library" / "Fonts"))
SANS = FONT_DIR / "AtkinsonHyperlegibleNext-Regular.ttf"
MONO = FONT_DIR / "AtkinsonHyperlegibleMono-Regular.ttf"

MU = "\u03bc"
NBSP = "\u00a0"
MINUS = "\u2212"
MICRO_SIGN = "\u00b5"
HASH_SALT = "phaeo-protoplast-drug-feature-heatmap"

# Fixed geometry in inches (never derived from renderer bounding boxes)
LEFT_IN = 3.35
RIGHT_IN = 1.50
TOP_IN = 1.05
PANEL_GAP_IN = 0.52
ROW_H_IN = 0.38
CB_GAP_IN = 0.22
CB_W_IN = 0.22

ANNO_PT = 11.5
Y_LABEL_PT = 13.5
X_LABEL_PT = 13.0
NOTE_PT = 11.5


def _load_heatmap_module():
    spec = importlib.util.spec_from_file_location(
        "drug_heatmap_html", ROOT / "scripts" / "15_drug_feature_heatmap.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _text_width_in(font_path: Path, points: float, text: str) -> float:
    from matplotlib import font_manager

    resolved = font_path if font_path.exists() else Path(font_manager.findfont("DejaVu Sans"))
    font = ImageFont.truetype(str(resolved), int(round(points)))
    return float(font.getlength(text)) / 72.0


def _signed_int(value: float, star: bool = False, dagger: bool = False) -> str:
    if not np.isfinite(value):
        return ""
    rounded = int(np.rint(value))
    if rounded == 0:
        text = "0"
    elif rounded > 0:
        text = f"+{rounded}"
    else:
        text = f"{MINUS}{abs(rounded)}"
    if star:
        text += "*"
    if dagger:
        text += "\u2020"
    return text


def _text_color(rgba: tuple[float, float, float, float]) -> str:
    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    lum = 0.2126 * _lin(float(rgba[0])) + 0.7152 * _lin(float(rgba[1])) + 0.0722 * _lin(float(rgba[2]))
    return "white" if lum < 0.45 else str(apc.charcoal)


def _drug_display_label(short_label: str, full_name: str) -> str:
    """Clear dose labels with NBSP and Greek mu for the static print figure."""
    mapping = {
        "1% DMSO": "1% DMSO",
        "2.5% DMSO": "2.5% DMSO",
        "Lat B 10": f"Lat B (10{NBSP}{MU}M)",
        "Lat B 25": f"Lat B (25{NBSP}{MU}M)",
        "Bleb 100": f"Bleb (100{NBSP}{MU}M)",
        "Bleb 250": f"Bleb (250{NBSP}{MU}M)",
        "CK-666 100": f"CK-666 (100{NBSP}{MU}M)",
        "CK-666 250": f"CK-666 (250{NBSP}{MU}M)",
        "CK-689 100": f"CK-689 (100{NBSP}{MU}M)",
        "CK-689 250": f"CK-689 (250{NBSP}{MU}M)",
        "SMIFH2 100": f"SMIFH2 (100{NBSP}{MU}M)",
        "SMIFH2 250": f"SMIFH2 (250{NBSP}{MU}M)",
        "Jasp 1": f"Jasp (1{NBSP}{MU}M)",
        "Jasp 5": f"Jasp (5{NBSP}{MU}M)",
        "Jasp 10": f"Jasp (10{NBSP}{MU}M)",
    }
    return mapping.get(short_label, full_name.replace(" ", NBSP))


def main() -> None:
    apc.mpl.setup()
    plt.rcParams["svg.hashsalt"] = HASH_SALT

    mod = _load_heatmap_module()
    frame = mod.load_frame()
    counts = mod.field_counts(frame)
    treatments, _notes = mod.kept_treatments(counts)
    records = mod.collect_fields(frame, treatments)
    panels_payload, grids, _skipped = mod.build_panels(records, treatments)

    n_rows = len(mod.FEATURES)
    n_cols = len(treatments)
    stacked = np.concatenate([g.ravel() for g in grids])
    limit = mod.color_limit(stacked)
    cmap = apc.gradients.red_blue.to_mpl_cmap().reversed()

    x_labels = [_drug_display_label(short, full) for full, short, _ctrl in treatments]
    y_labels = [label.replace(f" ({MU}", f" ({MU}") for _key, label in mod.FEATURES]

    longest_x = max(_text_width_in(SANS, X_LABEL_PT, lbl) for lbl in x_labels)
    bottom_in = longest_x + 0.42

    width, _ = apc.mpl.get_figure_dimensions("full_wide")
    panel_h_in = n_rows * ROW_H_IN
    height = TOP_IN + 2 * panel_h_in + PANEL_GAP_IN + bottom_in
    axes_w = width - LEFT_IN - RIGHT_IN

    fig = plt.figure(figsize=(width, height))

    # Panel A (top): Silica replete; Panel B (bottom): Silica depleted
    y_top_panel = bottom_in + panel_h_in + PANEL_GAP_IN
    y_bot_panel = bottom_in

    panel_specs = [
        ("A", panels_payload[0], grids[0], y_top_panel, False),
        ("B", panels_payload[1], grids[1], y_bot_panel, True),
    ]

    last_im = None
    for letter_tag, panel_info, grid, y0_in, show_x in panel_specs:
        ax = fig.add_axes((LEFT_IN / width, y0_in / height, axes_w / width, panel_h_in / height))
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
        ax.tick_params(axis="y", labelsize=Y_LABEL_PT)
        if show_x:
            ax.tick_params(axis="x", labelsize=X_LABEL_PT, pad=8)
            for lbl in ax.get_xticklabels():
                lbl.set_rotation(90)
                lbl.set_ha("right")
                lbl.set_va("center")
                lbl.set_rotation_mode("anchor")
                lbl.set_clip_on(False)
        else:
            ax.tick_params(axis="x", bottom=False, labelbottom=False)

        # Panel header with bold letter + subtitle
        fig.text(
            LEFT_IN / width,
            (y0_in + panel_h_in + 0.10) / height,
            f"{letter_tag}   {panel_info['title']} (UTEX{NBSP}646, Trials{NBSP}1\u20132)",
            ha="left",
            va="bottom",
            fontsize=15,
            fontweight="bold",
            color=str(apc.charcoal),
        )

        # Cell annotations
        by_rc = {(c["row"], c["col"]): c for c in panel_info["cells"]}
        for r in range(n_rows):
            for c in range(n_cols):
                cell = by_rc[(r, c)]
                if cell["blank"]:
                    continue
                val = float(grid[r, c])
                rgba = cmap((val + limit) / (2.0 * limit))
                label_txt = _signed_int(val, star=bool(cell["star"]), dagger=bool(cell["ck"]))
                ax.text(
                    c,
                    r,
                    label_txt,
                    ha="center",
                    va="center",
                    fontsize=ANNO_PT,
                    color=_text_color(rgba),
                    fontfamily="Atkinson Hyperlegible Mono",
                    clip_on=False,
                    zorder=3,
                )

    # Shared colorbar spanning both panels vertically
    cb_x = (LEFT_IN + axes_w + CB_GAP_IN) / width
    cb_y = y_bot_panel / height
    cb_h = (2 * panel_h_in + PANEL_GAP_IN) / height
    cax = fig.add_axes((cb_x, cb_y, CB_W_IN / width, cb_h))
    cbar = fig.colorbar(last_im, cax=cax)
    cbar.set_label("Percent difference from matched DMSO (%)", fontsize=13)
    ticks = mod.colorbar_ticks(limit)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([mod.plain_integer(t) for t in ticks])
    cbar.ax.tick_params(labelsize=12)
    for tick in cbar.ax.get_yticklabels():
        tick.set_fontfamily("Atkinson Hyperlegible Mono")

    # Top key notes (two lines so nothing clips at the right figure edge)
    fig.text(
        LEFT_IN / width,
        (height - 0.14) / height,
        f"* Holm-adjusted p{NBSP}<{NBSP}0.05 vs. matched DMSO (1% or 2.5%)\n"
        f"\u2020 Holm-adjusted p{NBSP}<{NBSP}0.05 for CK-666 vs. CK-689 at matched doses (none significant)",
        ha="left",
        va="top",
        fontsize=10.5,
        linespacing=1.35,
        color=str(apc.charcoal),
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    svg_path = OUT_PNG.with_suffix(".svg")
    plt.savefig(OUT_PNG, **apc.mpl.SAVEFIG_KWARGS_PRINT)
    plt.savefig(svg_path, **apc.mpl.SAVEFIG_KWARGS_PRINT)
    apc.mpl._fix_svg_fonts_for_illustrator(str(svg_path))
    plt.close(fig)

    # Flatten RGBA onto opaque white at 300 dpi
    image = Image.open(OUT_PNG).convert("RGBA")
    flat = Image.new("RGB", image.size, (255, 255, 255))
    flat.paste(image, mask=image.split()[-1])
    flat.save(OUT_PNG, dpi=(300, 300))

    svg_text = svg_path.read_text(encoding="utf-8")
    if MICRO_SIGN in svg_text:
        raise SystemExit("SVG contains U+00B5 micro sign; use U+03BC Greek mu")
    if MU not in svg_text:
        raise SystemExit("SVG is missing U+03BC Greek mu")
    print(f"wrote {OUT_PNG} ({flat.size[0]}x{flat.size[1]}) and {svg_path}")


if __name__ == "__main__":
    main()
