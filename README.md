# 2023-phaeo-protoplast-comments

[![Arcadia Pub](https://img.shields.io/badge/Arcadia-Pub-596F74.svg)](https://doi.org/10.57844/arcadia-fh8f-xz51)
[![BioImage Archive](https://img.shields.io/badge/BioImage%20Archive-S--BIAD4433-1f6f8b.svg)](https://doi.org/10.6019/S-BIAD4433)

## Purpose

This repository contains the computational reanalysis code, precompiled morphometry tables, and updated figures supporting the inline follow-up comments on the 2023 Arcadia Science pub "[Inducing protoplast formation in *Phaeodactylum tricornutum* by silica deprivation, enzymatic treatment, or cytoskeletal inhibition](https://doi.org/10.57844/arcadia-fh8f-xz51)." No new wet-lab data were collected; instead, we reanalyzed the archived 2022 plate-reader and microscopy datasets with automated Cellpose-SAM segmentation and per-well growth modeling, and deposited all 1,649 raw and annotated microscopy files (210.63 GB) in the [BioImage Archive (`S-BIAD4433`)](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD4433) (DOI: [10.6019/S-BIAD4433](https://doi.org/10.6019/S-BIAD4433)).

The codebase covers three analyses:

- **Exponential growth-rate fitting (`03`):** Per-well log-linear fits over 22–132 h of the eight-day OD₇₃₀ plate-reader trajectories (`data/prism_extracted/prism_values.csv`, *n* = 5 wells per strain), giving doubling times of 48.2 ± 2.5 h for CCMP 2560 (*R*² = 0.980–0.987) and 129.9 ± 7.9 h for UTEX 646 (*R*² = 0.964–0.984; vs. the ~100 h visual estimate in the 2023 text).
- **Automated Cellpose-SAM morphometry and classification (`02`, `04`, `08`):** 2D brightfield/DIC segmentation of the 669 archived fields (230,895 single cells: 3,395 across the 50-field Alcalase gradient and 227,500 across cytoskeletal inhibitor Trials 1–5, with inactive `(+)`-blebbistatin labeled separately from `(−)`-blebbistatin) using Cellpose-SAM (`cpsam`, `cellpose==4.2.1.1`, `diameter=None`, `flow_threshold=0.4`, `cellprob_threshold=0.0`, `normalize=True`), following the cloud-GPU Cellpose-SAM phenotyping workflow of Kraemer and Lane ([2026](https://doi.org/10.57844/arcadia-tb5a-ft98)). The compiled per-cell table (`results/cellpose_cell_features.csv.gz`), fixed-gate protoplast counts (`results/cellpose_field_summary.csv`), three-morphotype counts (`results/cellpose_morphotype_fields.csv`), and manual Alcalase counts (`results/manual_alcalase_protoplast.csv`) are committed in `results/`.
- **Trials 1–2 drug shape statistics (`15`, `16`, `18`):** Field-median percent differences from dose-matched 1% or 2.5% DMSO across 11 cell-shape descriptors and 15 treatments in the comparable 1×1-binned Trials 1–2 (June 9 and June 15, 2022; 305 DIC fields, 32,397 cells), tested with two-sided Mann–Whitney *U* tests and Holm step-down correction (including dose-matched `100 µM` and `250 µM CK-666` vs. `CK-689` comparisons), plus an interactive HTML heatmap (`figures/cellpose/drug_feature_heatmap.html`). Trials 3–5 (August 23, August 24, and October 6, 2022) are archived in `S-BIAD4433` and `results/cellpose_cell_features.csv.gz` but excluded from the primary drug comparison due to 2×2 camera binning (`0.3231 µm/px` vs. `0.1616 µm/px`), 5–30× denser or washed fields, incomplete high-dose coverage in Trials 3–4 (and 1–2 fields/condition in Trial 5), 19 of 26 missing morphological features in upstream segmentation tables, and pooled inactive `(+)`-blebbistatin.

## Installation and setup

`pyproject.toml` specifies Python 3.11+ with pinned tested versions including `arcadia-pycolor==0.7.2`; `envs/dev.yml` mirrors the same core dependencies for conda environments. Developed and tested on macOS (Apple Silicon `arm64`, Python 3.11) with cross-platform paths and fallbacks for Linux/x86_64.

```bash
git clone https://github.com/Arcadia-Science/2023-phaeo-protoplast-comments.git
cd 2023-phaeo-protoplast-comments
pip install -e .
```

To also run upstream Cellpose-SAM segmentation from raw `S-BIAD4433` microscopy files (`scripts/02_segment_cellpose.py`), install the optional `upstream` extra (GPU recommended):

```bash
pip install -e ".[upstream]"
```

**Font fallback:** Scripts optionally use Atkinson Hyperlegible fonts if present in `PHAEO_FONT_DIR` (defaulting to `~/Library/Fonts` on macOS) and fall back automatically to Matplotlib's bundled DejaVu Sans when absent.

## Input data provenance

- **`data/prism_extracted/prism_values.csv`:** Tidy numeric export extracted from the archived 2022 GraphPad Prism source tables (`AtanasGrowthCurve.pzfx`, `5_11_22_PtAlcalase.pzfx`, `ActinDrugsCombo.pzfx`, and companion 2022 Prism files) accompanying the original 2023 publication ([`10.57844/arcadia-fh8f-xz51`](https://doi.org/10.57844/arcadia-fh8f-xz51)).
- **`data/shape/cell_clusters.csv`:** Fixed 436-cell brightfield *Phaeodactylum tricornutum* morphotype reference table (cells cultured in F/2 and F/2 supplemented with peptone and yeast extract, measured across the seven shape descriptors in `phaeo_protoplast/shape.py` and labeled `oval-like`, `fusiform-like`, or `triradiate-like`) used to fit the three-cluster k-means classifier in `scripts/08_morphotypes.py`.

## Repository structure

```text
2023-phaeo-protoplast-comments/
├── data/
│   ├── prism_extracted/
│   │   └── prism_values.csv                   # Tidy numeric export of the 2022 GraphPad Prism tables
│   └── shape/
│       └── cell_clusters.csv                  # 436-cell brightfield reference table for morphotype k-means
├── envs/
│   └── dev.yml                                # Conda environment mirroring pyproject.toml
├── figures/
│   ├── addendum/
│   │   ├── fig_addendum_growth.png            # OD730 curves and fitted exponential doubling times
│   │   ├── fig_addendum_alcalase.png          # Alcalase protoplast peak, 3-morphotype shift, and PCA
│   │   ├── fig_addendum_drugs.png             # Cytoskeletal inhibitor protoplast superplots (Trials 1–2)
│   │   └── fig_addendum_drug_heatmap.png      # 11-metric Holm-adjusted drug shape heatmap (Trials 1–2)
│   └── cellpose/
│       └── drug_feature_heatmap.html          # Interactive single-cell/field drug shape heatmap (Trials 1–2)
├── phaeo_protoplast/
│   ├── config.py                              # BioImage Archive accession and session/figure mapping
│   └── shape.py                               # Seven-feature diatom morphotype descriptors
├── results/
│   ├── cellpose_cell_features.csv.gz          # Compressed per-cell morphometry table (230,895 cells)
│   ├── cellpose_field_summary.csv             # Per-field protoplast counts across all 669 DIC fields
│   ├── cellpose_morphotype_fields.csv         # Per-field oval/fusiform/triradiate counts
│   ├── growth_od730_doubling_times.csv        # Per-well exponential doubling times (CCMP 2560, UTEX 646)
│   └── manual_alcalase_protoplast.csv         # 2022 manual Fiji Cell Counter Alcalase counts
├── scripts/
│   ├── 02_segment_cellpose.py                 # Optional local/GPU Cellpose-SAM segmentation from S-BIAD4433
│   ├── 03_growth_curves.py                    # Fit per-well OD730 exponential doubling times
│   ├── 04_cellpose_analysis.py                # Compile per-cell/per-field tables & manual Alcalase CSV
│   ├── 08_morphotypes.py                      # Three-morphotype k-means + radial-arm classification
│   ├── 15_drug_feature_heatmap.py             # Run Holm-adjusted Mann–Whitney U tests & build HTML heatmap
│   ├── 16_plot_drug_heatmap_static.py         # Static heatmap helpers (and standalone PNG/SVG export)
│   └── 18_plot_streamlined_addendum.py        # Generate consolidated addendum figure panels
├── LICENSE
├── Makefile
└── pyproject.toml
```

## Reproducing the analyses and figures

### Tier 1: Direct reproduction from committed data (no GPU required)

All growth-rate fits, Trials 1–2 drug shape statistics, interactive HTML heatmap, manual Alcalase counts, and addendum figures reproduce directly from the committed inputs (`data/prism_extracted/prism_values.csv`, `data/shape/cell_clusters.csv`, and `results/`):

```bash
make growth                             # 03_growth_curves.py -> results/growth_od730_doubling_times.csv
make figures                            # 03, 18 -> figures/addendum/{growth,alcalase,drugs,drug_heatmap}.png
make heatmap                            # 15_drug_feature_heatmap.py -> figures/cellpose/drug_feature_heatmap.html
python3 scripts/04_cellpose_analysis.py # Regenerates results/manual_alcalase_protoplast.csv from prism_values.csv
```

(`scripts/16_plot_drug_heatmap_static.py` supplies the static heatmap rendering helpers imported by `18_plot_streamlined_addendum.py`, and when run directly also writes an uncompressed standalone copy to `figures/cellpose/drug_feature_heatmap.{png,svg}`.)

### Tier 2: Optional upstream re-segmentation from raw BioImage Archive images

1. Install the optional `upstream` dependencies (`pip install -e ".[upstream]"`).
2. Download the microscopy components from [BioImage Archive `S-BIAD4433`](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD4433) into `data/raw_images/` (preserving the BioImage Archive folder paths listed in `phaeo_protoplast/config.py`: `BIA_ARCHIVE_SESSIONS`).
3. Run Cellpose-SAM segmentation, table compilation, and morphotype classification:

```bash
python3 scripts/02_segment_cellpose.py --input-dir data/raw_images
python3 scripts/04_cellpose_analysis.py
python3 scripts/08_morphotypes.py
```

`02_segment_cellpose.py` automatically maps both BioImage Archive component folder paths and original session names into `data/cellpose/<figure_group>/<session>/` using `phaeo_protoplast/config.py`.

## Summary figures

- **Growth rates:** [`figures/addendum/fig_addendum_growth.png`](figures/addendum/fig_addendum_growth.png) — OD₇₃₀ exponential fits (CCMP 2560: 48.2 ± 2.5 h; UTEX 646: 129.9 ± 7.9 h).
- **Alcalase dose response:** [`figures/addendum/fig_addendum_alcalase.png`](figures/addendum/fig_addendum_alcalase.png) — Cellpose-SAM vs. 2022 manual counts, three-morphotype shift, and 26-feature PCA.
- **Cytoskeletal inhibitor Trials 1–2:** [`figures/addendum/fig_addendum_drugs.png`](figures/addendum/fig_addendum_drugs.png) — Protoplast superplots across the 305 DIC fields (32,397 cells) from Trials 1 and 2 with Trial 1 manual count overlays.
- **Multi-metric drug shape screen:** [`figures/addendum/fig_addendum_drug_heatmap.png`](figures/addendum/fig_addendum_drug_heatmap.png) and interactive HTML [`figures/cellpose/drug_feature_heatmap.html`](figures/cellpose/drug_feature_heatmap.html) — 11 shape metrics vs. dose-matched DMSO and CK-666 vs. CK-689 in Trials 1–2 (Holm-adjusted Mann–Whitney *U* tests).

## Data availability and citations

- **Microscopy archive:** BioImage Archive accession [`S-BIAD4433`](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD4433), DOI [`10.6019/S-BIAD4433`](https://doi.org/10.6019/S-BIAD4433) (1,649 files, 210.63 GB across five REMBI study components, CC BY 4.0).
- **Original publication:** MacQuarrie et al. (2023), *Inducing protoplast formation in Phaeodactylum tricornutum by silica deprivation, enzymatic treatment, or cytoskeletal inhibition*, Arcadia Science, DOI [`10.57844/arcadia-fh8f-xz51`](https://doi.org/10.57844/arcadia-fh8f-xz51).
- **Cloud-GPU Cellpose-SAM workflow:** Kraemer J, Lane R (2026), *Scaling single-cell phenotyping with Cellpose and cloud GPU compute*, Arcadia Science, DOI [`10.57844/arcadia-tb5a-ft98`](https://doi.org/10.57844/arcadia-tb5a-ft98).

## License

Code in this repository is released under the [MIT License](LICENSE).
