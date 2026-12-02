"""Per-cell morphotype shape descriptors measured from Cellpose label masks.

Implements the seven-feature diatom shape rule (oval-like, fusiform-like,
triradiate-like) used to classify segmented Phaeodactylum tricornutum cells.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.signal import find_peaks
from skimage.filters import gaussian
from skimage.measure import find_contours

MIN_WIDTH_UM = 2.2
MAX_THICKNESS_UM = 7.0
ARM_PROMINENCE = 0.10
ARM_BINS = 180

FEATURES = [
    "solidity",
    "circularity",
    "aspect_ratio",
    "extent",
    "eccentricity",
    "feret_over_eqd",
    "n_arms",
]


def radial_profile(crop: np.ndarray, bins: int = ARM_BINS, sigma: float = 1.0):
    """Normalized centroid-to-boundary distance as a function of polar angle."""
    crop = binary_fill_holes(crop)
    contours = find_contours(gaussian(np.pad(crop.astype(float), 3), sigma), 0.5)
    if not contours:
        return None
    points = max(contours, key=len) - 3
    centre = np.argwhere(crop).astype(float).mean(axis=0)
    delta = points - centre
    radius = np.hypot(delta[:, 0], delta[:, 1])
    angle = np.arctan2(delta[:, 1], delta[:, 0])
    index = ((angle + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    profile = np.zeros(bins)
    for i, r in zip(index, radius, strict=True):
        profile[i] = max(profile[i], r)
    filled = profile > 0
    if filled.sum() < bins // 2:
        return None
    positions = np.arange(bins)
    profile = np.interp(positions, positions[filled], profile[filled], period=bins)
    kernel = np.ones(9) / 9
    profile = np.convolve(np.r_[profile, profile, profile], kernel, mode="same")[bins : 2 * bins]
    return profile / profile.mean()


def arm_count(crop: np.ndarray, prominence: float = ARM_PROMINENCE) -> int:
    """Count radial contour peaks (3 for triradiate, 2 for fusiform, 1 for oval)."""
    profile = radial_profile(crop)
    if profile is None:
        return 0
    peaks, _ = find_peaks(np.r_[profile, profile, profile], prominence=prominence, height=1.0)
    return int(((peaks >= ARM_BINS) & (peaks < 2 * ARM_BINS)).sum())


def thickness_px(crop: np.ndarray) -> float:
    """Diameter (px) of the widest inscribed circle inside a cell mask."""
    return float(2 * distance_transform_edt(np.pad(binary_fill_holes(crop), 1)).max())
