"""NumPy loss functions for understanding class-imbalanced segmentation."""

from __future__ import annotations

import numpy as np


def sigmoid(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    positive = logits >= 0
    output = np.empty_like(logits)
    output[positive] = 1 / (1 + np.exp(-logits[positive]))
    exponential = np.exp(logits[~positive])
    output[~positive] = exponential / (1 + exponential)
    return output


def binary_cross_entropy_with_logits(logits: np.ndarray, target: np.ndarray) -> float:
    """Numerically stable mean binary cross-entropy."""
    logits = np.asarray(logits, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if logits.shape != target.shape:
        raise ValueError("logits and target must share shape")
    if np.any((target < 0) | (target > 1)):
        raise ValueError("target must lie in [0, 1]")
    values = np.maximum(logits, 0) - logits * target + np.log1p(np.exp(-np.abs(logits)))
    return float(values.mean())


def soft_dice_loss(logits: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """Differentiable Dice loss computed from logits."""
    probability = sigmoid(logits)
    target = np.asarray(target, dtype=np.float64)
    if probability.shape != target.shape:
        raise ValueError("logits and target must share shape")
    intersection = np.sum(probability * target)
    score = (2 * intersection + smooth) / (probability.sum() + target.sum() + smooth)
    return float(1 - score)


def tversky_loss(
    logits: np.ndarray,
    target: np.ndarray,
    *,
    alpha: float = 0.3,
    beta: float = 0.7,
    smooth: float = 1e-6,
) -> float:
    """Tversky loss; larger beta penalizes missed foreground more strongly."""
    if alpha < 0 or beta < 0:
        raise ValueError("alpha and beta must be non-negative")
    probability = sigmoid(logits)
    target = np.asarray(target, dtype=np.float64)
    true_positive = np.sum(probability * target)
    false_positive = np.sum(probability * (1 - target))
    false_negative = np.sum((1 - probability) * target)
    score = (true_positive + smooth) / (
        true_positive + alpha * false_positive + beta * false_negative + smooth
    )
    return float(1 - score)


def dice_bce_loss(logits: np.ndarray, target: np.ndarray, dice_weight: float = 0.5) -> float:
    """Weighted Dice/BCE combination used as an interpretable baseline."""
    if not 0 <= dice_weight <= 1:
        raise ValueError("dice_weight must be in [0, 1]")
    return (
        dice_weight * soft_dice_loss(logits, target)
        + (1 - dice_weight) * binary_cross_entropy_with_logits(logits, target)
    )
