"""Foreground-aware patch sampling for 2D and 3D segmentation arrays."""

from __future__ import annotations

import numpy as np


def extract_patch(array: np.ndarray, center: tuple[int, ...], size: tuple[int, ...]) -> np.ndarray:
    """Extract a centered patch, padding outside the image with zeros."""
    array = np.asarray(array)
    if array.ndim != len(center) or array.ndim != len(size):
        raise ValueError("center and size must match array dimensions")
    if any(length <= 0 for length in size):
        raise ValueError("patch sizes must be positive")
    output = np.zeros(size, dtype=array.dtype)
    source_slices = []
    target_slices = []
    for coordinate, length, dimension in zip(center, size, array.shape):
        start = coordinate - length // 2
        stop = start + length
        source_start, source_stop = max(0, start), min(dimension, stop)
        target_start = source_start - start
        source_slices.append(slice(source_start, source_stop))
        target_slices.append(slice(target_start, target_start + source_stop - source_start))
    output[tuple(target_slices)] = array[tuple(source_slices)]
    return output


def sample_centers(
    mask: np.ndarray,
    count: int,
    *,
    positive_fraction: float = 0.5,
    rng: np.random.Generator,
) -> list[tuple[int, ...]]:
    """Sample centers from foreground and background without hiding empty cases."""
    mask = np.asarray(mask, dtype=bool)
    if count <= 0:
        raise ValueError("count must be positive")
    if not 0 <= positive_fraction <= 1:
        raise ValueError("positive_fraction must be in [0, 1]")
    foreground = np.argwhere(mask)
    background = np.argwhere(~mask)
    requested_positive = round(count * positive_fraction)
    positive_count = requested_positive if len(foreground) else 0
    negative_count = count - positive_count
    if not len(background):
        positive_count, negative_count = count, 0

    def choose(points: np.ndarray, amount: int) -> list[tuple[int, ...]]:
        if amount == 0:
            return []
        indices = rng.choice(len(points), size=amount, replace=amount > len(points))
        return [tuple(int(value) for value in points[index]) for index in indices]

    centers = choose(foreground, positive_count) + choose(background, negative_count)
    rng.shuffle(centers)
    return centers
