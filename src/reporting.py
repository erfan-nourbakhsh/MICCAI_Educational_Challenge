"""Case-level aggregation that keeps failures visible beside averages."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

import numpy as np


def summarize_cases(records: Iterable[dict], metric: str, group_key: str | None = None) -> dict:
    """Return count, median, interquartile range, and worst-case ID."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[str(record[group_key]) if group_key else "all"].append(record)
    summary = {}
    for group, items in groups.items():
        values = np.asarray([float(item[metric]) for item in items])
        worst_index = int(np.argmin(values))
        summary[group] = {
            "count": len(items),
            "median": float(np.median(values)),
            "q1": float(np.percentile(values, 25)),
            "q3": float(np.percentile(values, 75)),
            "worst_case": items[worst_index]["case_id"],
            "worst_value": float(values[worst_index]),
        }
    return summary
