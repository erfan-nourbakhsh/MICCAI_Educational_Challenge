"""Transparent preprocessing helpers used by the teaching notebooks.

These functions operate on NumPy arrays so learners can inspect every step. A
production pipeline should also preserve image affine, orientation, spacing,
and transform history through a medical-imaging framework such as MONAI.
"""

from __future__ import annotations

import numpy as np


def ct_window(image: np.ndarray, level: float, width: float) -> np.ndarray:
    """Clip a CT image to a window and scale it to [0, 1]."""
    if width <= 0:
        raise ValueError("width must be positive")
    image = np.asarray(image, dtype=np.float32)
    low, high = level - width / 2, level + width / 2
    return np.clip((image - low) / (high - low), 0.0, 1.0)


def percentile_scale(
    image: np.ndarray,
    lower: float = 1.0,
    upper: float = 99.0,
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Robustly scale intensities using percentiles from a valid region."""
    image = np.asarray(image, dtype=np.float32)
    if not 0 <= lower < upper <= 100:
        raise ValueError("percentiles must satisfy 0 <= lower < upper <= 100")
    values = image[np.asarray(mask, dtype=bool)] if mask is not None else image.ravel()
    if values.size == 0:
        raise ValueError("mask selects no values")
    low, high = np.percentile(values, [lower, upper])
    if high <= low:
        return np.zeros_like(image)
    return np.clip((image - low) / (high - low), 0.0, 1.0)


def zscore(image: np.ndarray, *, mask: np.ndarray | None = None) -> np.ndarray:
    """Standardize an image using statistics from the selected foreground."""
    image = np.asarray(image, dtype=np.float32)
    selected = np.asarray(mask, dtype=bool) if mask is not None else np.ones_like(image, dtype=bool)
    values = image[selected]
    if values.size == 0:
        raise ValueError("mask selects no values")
    standard_deviation = float(values.std())
    if standard_deviation == 0:
        return np.zeros_like(image)
    return (image - float(values.mean())) / standard_deviation


def remap_labels(mask: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    """Remap integer labels and fail if an unexpected source label appears."""
    mask = np.asarray(mask)
    present = {int(value) for value in np.unique(mask)}
    unknown = present.difference(mapping)
    if unknown:
        raise ValueError(f"unmapped labels: {sorted(unknown)}")
    output = np.empty(mask.shape, dtype=np.int16)
    for source, target in mapping.items():
        output[mask == source] = target
    return output


def random_flip(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    axis: int,
    probability: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the same random spatial transform to image and mask."""
    if image.shape != mask.shape:
        raise ValueError("image and mask must share shape")
    if not 0 <= probability <= 1:
        raise ValueError("probability must be in [0, 1]")
    if rng.random() >= probability:
        return image.copy(), mask.copy()
    return np.flip(image, axis=axis).copy(), np.flip(mask, axis=axis).copy()
