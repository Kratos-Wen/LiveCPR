"""Summary statistics used by the protocol."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def auroc(scores: Sequence[float], labels: Sequence[bool], min_per_class: int = 5) -> float:
    """Area under the ROC curve, with tied scores sharing their mean rank.

    Returns ``nan`` if either class has fewer than ``min_per_class`` members.
    """
    x = np.asarray(scores, float)
    y = np.asarray(labels, bool)
    positives, negatives = int(y.sum()), int((~y).sum())
    if positives < min_per_class or negatives < min_per_class:
        return float("nan")
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    for value in np.unique(x):
        tied = x == value
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    return float((ranks[y].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def area_under_precision_recall(points: Iterable[tuple[float, float]]) -> float:
    """Area under a precision-recall curve given as ``(recall, precision)`` points.

    The curve is made non-increasing: at each recall the best precision reached at that recall or
    beyond is used.
    """
    curve = sorted(set(points))
    area = curve[0][0] * max(p for _, p in curve)
    for i in range(1, len(curve)):
        area += (curve[i][0] - curve[i - 1][0]) * max(p for _, p in curve[i:])
    return float(area)
