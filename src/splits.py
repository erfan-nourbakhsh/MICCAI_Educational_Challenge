"""Patient-level split helpers with explicit leakage checks."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def grouped_kfold(patient_ids: Sequence[str], folds: int = 5, seed: int = 2026) -> list[list[str]]:
    """Assign unique patient IDs to deterministic, approximately equal folds."""
    unique = sorted(set(patient_ids))
    if folds < 2 or folds > len(unique):
        raise ValueError("folds must be between 2 and number of unique patients")
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    return [unique[index::folds] for index in range(folds)]


def assert_disjoint(*groups: Sequence[str]) -> None:
    """Fail when any patient ID occurs in more than one split."""
    seen: set[str] = set()
    for group in groups:
        overlap = seen.intersection(group)
        if overlap:
            raise ValueError(f"patient leakage: {sorted(overlap)}")
        seen.update(group)
