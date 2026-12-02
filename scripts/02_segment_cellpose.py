"""Segment BioImage Archive (S-BIAD4433) microscopy fields locally with Cellpose-SAM.

Implements a standalone local runner for the Cellpose-SAM single-cell
segmentation and morphometry workflow described in Kraemer & Lane (2026),
"Scaling single-cell phenotyping with Cellpose and cloud GPU compute"
(DOI: 10.57844/arcadia-tb5a-ft98).

Requires the optional upstream dependencies (``pip install -e ".[upstream]"``)
and the raw microscopy files downloaded from BioImage Archive accession
S-BIAD4433 (DOI: 10.6019/S-BIAD4433) into ``data/raw_images/`` (preserving
either the BioImage Archive folder layout or original session directory names).

For each counting field, this script extracts one 2D brightfield/DIC plane,
runs Cellpose-SAM (``cpsam``, ``cellpose==4.2.1.1``), and writes three files
under ``data/cellpose/<figure_group>/<session>/``:

- ``{stem}_measurements.csv``: per-cell shape, intensity, and cell-probability table
- ``{stem}_mask.tif``: integer label mask
- ``{stem}_seg.npz``: mask, outlines, flows, cell probability, and style vector

Usage:
    python3 scripts/02_segment_cellpose.py --input-dir data/raw_images
    python3 scripts/02_segment_cellpose.py --input-dir data/raw_images --session 6_9_22_PtActinDrugs
    python3 scripts/02_segment_cellpose.py --input-dir data/raw_images --smoke
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from phaeo_protoplast.config import (  # noqa: E402
    BIA_ARCHIVE_SESSIONS,
    CORE_SESSIONS,
    DATA_DIR,
    MAX_BYTES,
    SKIP_STEMS,
    figure_group,
)

REGION_PROPERTIES = (
    "label",
    "area",
    "area_bbox",
    "area_convex",
    "area_filled",
    "axis_major_length",
    "axis_minor_length",
    "bbox",
    "centroid",
    "centroid_local",
    "eccentricity",
    "equivalent_diameter_area",
    "euler_number",
    "extent",
    "feret_diameter_max",
    "intensity_max",
    "intensity_mean",
    "intensity_min",
    "orientation",
    "perimeter",
    "perimeter_crofton",
    "solidity",
    "moments_hu",
    "inertia_tensor_eigvals",
)

# Discover Echo Revolution 20x RGB camera pixel size (um/px) for TIFFs lacking voxel metadata.
DISCOVER_ECHO_20X_UM_PER_PX = 0.177


def _looks_like_tiff(path: Path) -> bool:
    """Return True when a file uses TIFF byte order even if the extension is .nd2."""
    with path.open("rb") as handle:
        magic = handle.read(4)
    return magic in {b"II*\x00", b"MM\x00*"}


def _first_plane(path: Path, default_pixel_size: float | None = None):
    """Extract one 2D plane and its pixel size in micrometers."""
    import numpy as np

    if path.suffix.lower() in {".tif", ".tiff"} or _looks_like_tiff(path):
        import tifffile

        with tifffile.TiffFile(path) as handle:
            plane = np.squeeze(handle.pages[0].asarray())
        if plane.ndim == 3:
            plane = plane[..., 0] if plane.shape[-1] in {3, 4} else plane[0]
        if plane.ndim != 2:
            raise ValueError(f"{path.name} produced shape {plane.shape}")
        return plane.astype("float32"), default_pixel_size

    import nd2

    with nd2.ND2File(path) as handle:
        sizes = dict(handle.sizes)
        axes = list(sizes)
        channels = [channel.channel.name for channel in handle.metadata.channels]
        array = handle.to_dask()
        index = [slice(None)] * array.ndim
        for axis_name in ("T", "Z", "P"):
            if axis_name in axes:
                position = sizes[axis_name] // 2 if axis_name == "Z" else 0
                index[axes.index(axis_name)] = position
        if "C" in axes:
            preferred = 0
            for name in ("Mono", "BF", "DIC", "TD"):
                if name in channels:
                    preferred = channels.index(name)
                    break
            index[axes.index("C")] = preferred
        plane = np.asarray(array[tuple(index)])
        if "S" in axes and plane.ndim == 3:
            plane = plane[..., 0]
        plane = np.squeeze(plane)
        if plane.ndim != 2:
            raise ValueError(f"{path.name} produced shape {plane.shape} from axes {axes}")
        try:
            pixel_size = float(handle.voxel_size().x)
        except Exception:
            pixel_size = default_pixel_size
    return plane.astype("float32"), pixel_size


def _as_numpy(value):
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def intensity_sd(mask, intensity):
    """Standard deviation of pixel intensities inside one segmented cell."""
    values = intensity[mask]
    return float(values.std()) if values.size else 0.0


def _measure(mask, plane, cellprob, pixel_size):
    """Compute per-cell region properties, intensity summaries, and micrometer-scaled axes."""
    import numpy as np
    import pandas as pd
    from scipy import ndimage
    from skimage.measure import regionprops_table

    table = pd.DataFrame(
        regionprops_table(
            mask,
            intensity_image=plane,
            properties=REGION_PROPERTIES,
            extra_properties=[intensity_sd],
        )
    )
    if table.empty:
        return table

    labels = table["label"].to_numpy()
    table["mean_cellprob"] = ndimage.mean(cellprob, labels=mask, index=labels)
    table["max_cellprob"] = ndimage.maximum(cellprob, labels=mask, index=labels)
    area = table["area"].to_numpy(dtype=float)
    perimeter = table["perimeter"].to_numpy(dtype=float)
    minor = table["axis_minor_length"].to_numpy(dtype=float)
    minor = np.where(minor == 0, np.nan, minor)
    table["area_px"] = area
    table["perimeter_px"] = perimeter
    table["mean_intensity"] = table["intensity_mean"]
    table["circularity"] = np.where(perimeter > 0, 4 * np.pi * area / perimeter**2, 0.0)
    table["aspect_ratio"] = table["axis_major_length"].to_numpy(dtype=float) / minor
    height, width = mask.shape
    table["touches_border"] = (
        (table["bbox-0"] == 0)
        | (table["bbox-1"] == 0)
        | (table["bbox-2"] == height)
        | (table["bbox-3"] == width)
    ).astype(int)
    if pixel_size:
        scale = float(pixel_size)
        table["area_um2"] = area * scale**2
        table["perimeter_um"] = perimeter * scale
        table["minor_axis_um"] = table["axis_minor_length"] * scale
        table["major_axis_um"] = table["axis_major_length"] * scale
        table["equivalent_diameter_um"] = table["equivalent_diameter_area"] * scale
        table["feret_diameter_max_um"] = table["feret_diameter_max"] * scale
        table["centroid_row_um"] = table["centroid-0"] * scale
        table["centroid_col_um"] = table["centroid-1"] * scale
    return table


def _write_outputs(folder: Path, stem: str, masks, flows, styles, table, pixel_size) -> None:
    """Write the label mask, measurement CSV, and full Cellpose arrays."""
    import numpy as np
    import tifffile
    from cellpose.utils import masks_to_outlines
    from cellpose.version import version as cellpose_version

    folder.mkdir(parents=True, exist_ok=True)
    mask = _as_numpy(masks)
    dtype = np.uint16 if int(mask.max(initial=0)) < 65535 else np.uint32
    mask = mask.astype(dtype, copy=False)
    outlines = (mask * masks_to_outlines(mask)).astype(dtype, copy=False)
    flow_hsv = _as_numpy(flows[0])
    flow_dp = _as_numpy(flows[1]).astype(np.float32, copy=False)
    cellprob = _as_numpy(flows[2]).astype(np.float32, copy=False)
    style = _as_numpy(styles)

    csv_path = folder / f"{stem}_measurements.csv"
    mask_path = folder / f"{stem}_mask.tif"
    seg_path = folder / f"{stem}_seg.npz"

    table.to_csv(csv_path, index=False)
    tifffile.imwrite(mask_path, mask, compression="zlib")
    meta = json.dumps(
        {
            "cellpose": cellpose_version,
            "pixel_size_um": pixel_size,
            "diameter": None,
            "flow_threshold": 0.4,
            "cellprob_threshold": 0.0,
            "normalize": True,
        }
    )
    np.savez_compressed(
        seg_path,
        masks=mask,
        outlines=outlines,
        flow_hsv=flow_hsv,
        dP=flow_dp,
        cellprob=cellprob,
        styles=style,
        meta=np.array(meta),
    )


def _discover_inputs(input_dir: Path, session_filter: str = "") -> list[tuple[str, str, Path]]:
    """Map BioImage Archive or original session folders under ``input_dir`` to image paths."""
    items: list[tuple[str, str, Path]] = []
    candidates: list[tuple[str, Path]] = []
    for archive_rel, session_name in BIA_ARCHIVE_SESSIONS.items():
        arch_dir = input_dir / archive_rel
        raw_dir = input_dir / session_name
        if arch_dir.is_dir():
            candidates.append((session_name, arch_dir))
        elif raw_dir.is_dir():
            candidates.append((session_name, raw_dir))

    for session_name, session_dir in candidates:
        group = figure_group(session_name)
        if session_filter and session_filter not in {session_name, group}:
            continue
        for path in sorted(session_dir.rglob("*")):
            if not path.is_file():
                continue
            name = path.name
            if name.startswith("._") or "Counter Window" in name or "Counter_Window" in name:
                continue
            if path.suffix.lower() not in {".nd2", ".tif", ".tiff"}:
                continue
            if path.stem in SKIP_STEMS:
                continue
            if path.stat().st_size > MAX_BYTES:
                continue
            items.append((session_name, group, path))
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DATA_DIR / "raw_images",
        help="Root directory containing downloaded S-BIAD4433 or session folders",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_DIR / "cellpose",
        help="Output directory for Cellpose masks and measurements",
    )
    parser.add_argument(
        "--session",
        default="",
        help="Optional session name or figure_group to segment",
    )
    parser.add_argument("--smoke", action="store_true", help="Segment only the first field")
    parser.add_argument("--no-gpu", action="store_true", help="Force CPU execution")
    args = parser.parse_args()

    if not args.input_dir.exists():
        print(
            f"Input directory {args.input_dir} does not exist. "
            f"Download BioImage Archive accession S-BIAD4433 first.",
            file=sys.stderr,
        )
        return 1

    try:
        import torch
        from cellpose import models
    except ImportError as exc:
        print(
            f"Missing upstream segmentation dependency ({exc}). "
            'Install with: pip install -e ".[upstream]"',
            file=sys.stderr,
        )
        return 1

    items = _discover_inputs(args.input_dir, args.session)
    if args.smoke:
        items = items[:1]
    if not items:
        print(
            f"No matching .nd2/.tif files found under {args.input_dir} "
            f"(sessions: {list(CORE_SESSIONS)})"
        )
        return 0

    use_gpu = (not args.no_gpu) and (torch.cuda.is_available() or torch.backends.mps.is_available())
    model = models.CellposeModel(gpu=use_gpu)
    print(f"Segmenting {len(items)} fields (gpu={use_gpu})")

    for session_name, group, path in items:
        out_dir = args.output_dir / group / session_name
        stem = path.stem
        required = (
            out_dir / f"{stem}_measurements.csv",
            out_dir / f"{stem}_mask.tif",
            out_dir / f"{stem}_seg.npz",
        )
        if all(p.exists() for p in required):
            continue
        default_scale = DISCOVER_ECHO_20X_UM_PER_PX if group == "fig5_silica_alcalase" else None
        plane, pixel_size = _first_plane(path, default_pixel_size=default_scale)
        masks, flows, styles = model.eval(
            plane,
            diameter=None,
            flow_threshold=0.4,
            cellprob_threshold=0.0,
            normalize=True,
        )
        cellprob = _as_numpy(flows[2])
        table = _measure(_as_numpy(masks), plane, cellprob, pixel_size)
        _write_outputs(out_dir, stem, masks, flows, styles, table, pixel_size)
        print(f"{len(table):5d} cells  {group}/{session_name}/{stem}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
