"""Past-time temporal logic over a step grid, with interval semantics.

A signal is an array of robustness values in ``[-1, 1]``, one per decision step: the proposition
holds where the value is positive. An :class:`Interval` carries two such arrays. ``lo`` is the
robustness that the evidence supports, ``hi`` the robustness that the evidence does not rule out,
and ``hi - lo`` the ignorance. Conjunction is the minimum, disjunction the maximum, and negation
changes the sign and swaps the bounds. With zero ignorance the semantics is the usual point
semantics.
"""

from __future__ import annotations

import functools

import numpy as np

STEP_SECONDS = 2.0
"""Length of one decision step."""


class Interval:
    """A signal with a lower and an upper bound.

    Args:
        lo: Lower bound per step.
        hi: Upper bound per step; equal to ``lo`` if omitted.
    """

    __array_priority__ = 1000

    def __init__(self, lo, hi=None):
        self.lo = np.asarray(lo, float)
        self.hi = self.lo.copy() if hi is None else np.asarray(hi, float)

    @staticmethod
    def of(x) -> "Interval":
        """``x`` as an interval."""
        return x if isinstance(x, Interval) else Interval(np.asarray(x, float))

    def __len__(self) -> int:
        return len(self.lo)

    def __neg__(self) -> "Interval":
        return Interval(-self.hi, -self.lo)

    def __add__(self, other) -> "Interval":
        other = Interval.of(other)
        return Interval(self.lo + other.lo, self.hi + other.hi)

    __radd__ = __add__

    def __mul__(self, factor) -> "Interval":
        factor = np.asarray(factor, float)
        a, b = self.lo * factor, self.hi * factor
        return Interval(np.minimum(a, b), np.maximum(a, b))

    __rmul__ = __mul__

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__":
            return NotImplemented
        if ufunc in (np.maximum, np.minimum):
            a, b = (Interval.of(x) for x in inputs)
            return Interval(ufunc(a.lo, b.lo), ufunc(a.hi, b.hi))
        if ufunc is np.add:
            return Interval.of(inputs[0]) + inputs[1]
        if ufunc is np.negative:
            return -inputs[0]
        if ufunc is np.multiply:
            interval, factor = (inputs[0], inputs[1]) if isinstance(inputs[0], Interval) else (inputs[1], inputs[0])
            return interval * factor
        return NotImplemented


def midpoint(x) -> np.ndarray:
    """Point value of a signal: the midpoint of an interval, the signal itself otherwise."""
    return (x.lo + x.hi) / 2 if isinstance(x, Interval) else x


def lower(x) -> np.ndarray:
    """Lower bound of a signal."""
    return x.lo if isinstance(x, Interval) else x


def robustness(margin, scale) -> np.ndarray:
    """Robustness of a margin: ``margin / scale``, saturated at -1 and 1."""
    return np.clip(margin / scale, -1, 1)


def discount(x, weight) -> Interval:
    """Widen a signal towards total ignorance ``[-1, 1]`` by ``weight`` in ``[0, 1]``."""
    x = np.asarray(x, float)
    weight = np.clip(np.asarray(weight, float), 0, 1)
    return Interval(x - weight * (x + 1), x + weight * (1 - x))


def AND(*signals):
    """Conjunction."""
    return functools.reduce(np.minimum, signals)


def OR(*signals):
    """Disjunction."""
    return functools.reduce(np.maximum, signals)


def NOT(signal):
    """Negation."""
    return -signal


def once(x, a: float = 0, b: float | None = None):
    """``x`` held at some step between ``b`` and ``a`` seconds ago (``b`` omitted: at any earlier time)."""
    if isinstance(x, Interval):
        return Interval(once(x.lo, a, b), once(x.hi, a, b))
    n = len(x)
    b = n * STEP_SECONDS if b is None else b
    ia, ib = int(round(a / STEP_SECONDS)), int(round(b / STEP_SECONDS))
    return np.array([x[max(0, i - ib): i - ia + 1].max() if i - ia >= 0 else -1.0 for i in range(n)])


def first(x):
    """``x`` holds now and never held before."""
    if isinstance(x, Interval):
        before_lo = np.concatenate([[-1.0], np.maximum.accumulate(x.lo)[:-1]])
        before_hi = np.concatenate([[-1.0], np.maximum.accumulate(x.hi)[:-1]])
        return Interval(np.minimum(x.lo, -before_hi), np.minimum(x.hi, -before_lo))
    before = np.concatenate([[-1.0], np.maximum.accumulate(x)[:-1]])
    return np.minimum(x, -before)


def previous(x):
    """``x`` one step ago (false at the first step)."""
    if isinstance(x, Interval):
        return Interval(previous(x.lo), previous(x.hi))
    return np.concatenate([[-1.0], x[:-1]])


def guarded(guard, x):
    """``x`` under a guard, with the guard ranked first.

    Values whose guard holds occupy ``[1/3, 1]`` of the scale and the others ``[-1, -1/3]``; the
    order within each part is that of ``x``.
    """
    if isinstance(guard, Interval) or isinstance(x, Interval):
        guard, x = Interval.of(guard), Interval.of(x)
        return Interval(np.where(guard.lo > 0, x.lo + 2.0, x.lo - 2.0) / 3.0,
                        np.where(guard.hi > 0, x.hi + 2.0, x.hi - 2.0) / 3.0)
    return np.where(guard > 0, x + 2.0, x - 2.0) / 3.0


def smooth(x, alpha: float = 0.5):
    """Exponential moving average over steps, applied to each bound of an interval."""
    if isinstance(x, Interval):
        return Interval(smooth(x.lo, alpha), smooth(x.hi, alpha))
    out = np.array(x, float)
    for i in range(1, len(out)):
        out[i] = alpha * out[i - 1] + (1 - alpha) * out[i]
    return out
