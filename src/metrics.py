"""Small, inspectable binary-segmentation metrics for teaching.

Arrays are interpreted as boolean masks. Distances use pixel or voxel index units;
convert coordinates with physical spacing before making distance claims on real data.
"""

from __future__ import annotations

from collections import deque
from typing import Iterable

import numpy as np


def _binary_pair(reference: np.ndarray, prediction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    reference = np.asarray(reference, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    if reference.shape != prediction.shape:
        raise ValueError(f"shape mismatch: {reference.shape} != {prediction.shape}")
    if reference.ndim not in (2, 3):
        raise ValueError("only 2D and 3D masks are supported")
    return reference, prediction


def dice(reference: np.ndarray, prediction: np.ndarray, *, empty_value: float = 1.0) -> float:
    """Sørensen–Dice overlap, with explicit both-empty behavior."""
    reference, prediction = _binary_pair(reference, prediction)
    denominator = int(reference.sum()) + int(prediction.sum())
    if denominator == 0:
        return empty_value
    return 2.0 * np.logical_and(reference, prediction).sum() / denominator


def iou(reference: np.ndarray, prediction: np.ndarray, *, empty_value: float = 1.0) -> float:
    """Intersection over union, also called Jaccard index."""
    reference, prediction = _binary_pair(reference, prediction)
    union = np.logical_or(reference, prediction).sum()
    if union == 0:
        return empty_value
    return np.logical_and(reference, prediction).sum() / union


def false_positive_count(reference: np.ndarray, prediction: np.ndarray) -> int:
    """Predicted foreground elements unsupported by the reference."""
    reference, prediction = _binary_pair(reference, prediction)
    return int(np.logical_and(~reference, prediction).sum())


def _neighbors(index: tuple[int, ...], shape: tuple[int, ...]) -> Iterable[tuple[int, ...]]:
    for axis in range(len(shape)):
        for delta in (-1, 1):
            neighbor = list(index)
            neighbor[axis] += delta
            if 0 <= neighbor[axis] < shape[axis]:
                yield tuple(neighbor)


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    """Return face-connected components as boolean masks."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim not in (2, 3):
        raise ValueError("only 2D and 3D masks are supported")
    unseen = mask.copy()
    result: list[np.ndarray] = []
    for start_array in np.argwhere(mask):
        start = tuple(int(value) for value in start_array)
        if not unseen[start]:
            continue
        component = np.zeros_like(mask)
        queue = deque([start])
        unseen[start] = False
        while queue:
            index = queue.popleft()
            component[index] = True
            for neighbor in _neighbors(index, mask.shape):
                if unseen[neighbor]:
                    unseen[neighbor] = False
                    queue.append(neighbor)
        result.append(component)
    return result


def lesion_recall(reference: np.ndarray, prediction: np.ndarray) -> float:
    """Fraction of reference components touched by at least one predicted element."""
    reference, prediction = _binary_pair(reference, prediction)
    lesions = connected_components(reference)
    if not lesions:
        return float("nan")
    detected = sum(bool(np.logical_and(lesion, prediction).any()) for lesion in lesions)
    return detected / len(lesions)


def _surface(mask: np.ndarray) -> np.ndarray:
    surface = np.zeros_like(mask)
    for index_array in np.argwhere(mask):
        index = tuple(int(value) for value in index_array)
        if any(not mask[neighbor] for neighbor in _neighbors(index, mask.shape)):
            surface[index] = True
            continue
        if any(index[axis] in (0, mask.shape[axis] - 1) for axis in range(mask.ndim)):
            surface[index] = True
    return surface


def hd95(
    reference: np.ndarray,
    prediction: np.ndarray,
    *,
    spacing: tuple[float, ...] | None = None,
) -> float:
    """Symmetric 95th-percentile Hausdorff distance using physical coordinates."""
    reference, prediction = _binary_pair(reference, prediction)
    if not reference.any() or not prediction.any():
        return float("inf")
    if spacing is None:
        spacing = (1.0,) * reference.ndim
    if len(spacing) != reference.ndim or any(value <= 0 for value in spacing):
        raise ValueError("spacing must contain one positive value per dimension")
    reference_points = np.argwhere(_surface(reference)) * np.asarray(spacing)
    prediction_points = np.argwhere(_surface(prediction)) * np.asarray(spacing)
    distances = np.sqrt(((reference_points[:, None] - prediction_points[None, :]) ** 2).sum(axis=2))
    symmetric = np.concatenate((distances.min(axis=1), distances.min(axis=0)))
    return float(np.percentile(symmetric, 95))
