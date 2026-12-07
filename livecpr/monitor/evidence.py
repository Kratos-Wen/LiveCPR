"""Evidence of one stream, and the facts that are measured rather than asked.

The monitor reads four kinds of evidence: the answers of a multimodal model to yes/no questions,
the vertical motion of the rescuer's upper body, whether the rescuer is in view, and the rescuer's
speech. This module holds them, derives the measured compression rhythm, and calibrates the
model's answers without labels.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

KEYWORDS = {
    "scene": r"安全|环境|周围|safe|scene|surround",
    "responsive": r"先生|女士|你怎么|醒醒|听得到|听到吗|能听|hello|are you ok|can you hear|wake",
    "call": r"120|急救|呼救|帮忙|帮我|AED|除颤|call|help|911|999|995|ambulance|defib",
    "breath": r"呼吸|breath",
    "pulse": r"脉搏|颈动脉|pulse",
    "clear": r"离开|闪开|让开|都不要碰|clear|stand back|everyone away|don.t touch",
}
"""What the rescuer says when performing a spoken step, in Chinese and English."""


@dataclass
class Evidence:
    """Everything the monitor is given about one stream.

    Attributes:
        sid: Identifier of the recording.
        times: Decision steps in seconds, shape ``(n,)``, two seconds apart.
        predicates: Probability per step that the model answers yes to each predicate question
            ("is the rescuer checking the breathing?"). ``nan`` where there is no answer.
        judgements: Probability per step that the model answers yes to each item question
            ("is the rescuer making this mistake?"), keyed by item number.
        motion: ``(t, v)``: vertical velocity of the rescuer's upper body per video frame, or
            ``None`` if it was not measured.
        visibility: ``(t, visible)``: whether a body or a hand was detected, per sampled frame, or
            ``None`` if it was not measured.
        speech: Utterances of the rescuer as ``(time at which the utterance ended, text)``.
        frame_rate: Frames per second of the video behind ``motion``. If omitted, it is estimated
            from the frame times of the whole stream.
    """

    sid: str
    times: np.ndarray
    predicates: dict
    judgements: dict
    motion: Optional[tuple] = None
    visibility: Optional[tuple] = None
    speech: list = field(default_factory=list)
    frame_rate: Optional[float] = None

    def __post_init__(self):
        self.times = np.asarray(self.times, float)
        self.predicates = {k: np.asarray(v, float) for k, v in self.predicates.items()}
        self.judgements = {int(k): np.asarray(v, float) for k, v in self.judgements.items()}


# ---- measured compression rhythm

def _trailing_mean(x: np.ndarray, m: int) -> np.ndarray:
    c = np.cumsum(np.concatenate([[0.0], x]))
    i = np.arange(1, len(x) + 1)
    j = np.maximum(i - m, 0)
    return (c[i] - c[j]) / (i - j)


def strokes(motion: Optional[tuple], frame_rate: Optional[float] = None, spacing: float = 0.33,
            amplitude: float = 0.3) -> np.ndarray:
    """Times of the compression strokes, from the motion of the rescuer's upper body.

    The velocity is freed of its mean over the last second and smoothed over the last twelfth of a
    second. A stroke is a local maximum above ``amplitude`` times the 90th percentile of the
    absolute velocity observed so far, at least ``spacing`` seconds after the one before. A maximum
    is known one frame later, and the time of that frame is the time of the stroke. Nothing after
    a frame enters what is computed at that frame.
    """
    if motion is None or len(motion[0]) < 50:
        return np.zeros(0)
    t, v = np.asarray(motion[0], float), np.asarray(motion[1], float)
    fps = frame_rate or 1 / np.median(np.diff(t))
    v = v - _trailing_mean(v, max(1, int(fps)))
    v = _trailing_mean(v, max(1, int(fps // 12)))
    apart, second = int(spacing * fps), max(1, int(fps))
    level = np.full(len(v), np.inf)  # updated every second; no stroke in the first second
    for g in range(second, len(v), second):
        level[g:g + second] = np.percentile(np.abs(v[:g]), 90) + 1e-6
    peaks = np.flatnonzero((v[1:-1] > v[:-2]) & (v[1:-1] >= v[2:])) + 1
    out, last = [], -10 ** 9
    for i in peaks:
        if v[i] > amplitude * level[i] and i - last >= apart:
            out.append(t[i + 1])
            last = i
    return np.array(out)


def _split(values: np.ndarray) -> float:
    """Otsu split of a set of values; ``nan`` if they cannot be split."""
    x = np.sort(np.asarray(values, float))
    n = len(x)
    if n < 2 or x[0] == x[-1]:
        return np.nan
    c = np.cumsum(x)
    i = np.arange(1, n)
    below, above = c[:-1] / i, (c[-1] - c[:-1]) / (n - i)
    between = i * (n - i) * (below - above) ** 2
    between[x[1:] == x[:-1]] = -1.0
    k = int(np.argmax(between))
    return (x[k] + x[k + 1]) / 2


def compression_runs(stroke_times: np.ndarray, times: np.ndarray, earlier_log_intervals: np.ndarray):
    """Whether compressions are in progress, their rate, and the time since the last stroke, per step.

    A run of compressions is a sequence of strokes whose intervals are shorter than the pauses
    between runs. The boundary between the two is the Otsu split of the logarithms of the
    inter-stroke intervals, taken over the streams processed before and this stream up to the
    latest stroke. A run is in progress while the time since its last stroke is below the boundary
    and it holds at least three strokes; its rate is 60 over the median interval of its strokes.

    Args:
        stroke_times: Stroke times of this stream.
        times: Decision steps.
        earlier_log_intervals: Logarithms of the inter-stroke intervals of the streams processed before.

    Returns:
        ``(state, rate, gap)``: 1 or -1, the rate per minute (``nan`` outside a run), and the
        seconds since the last stroke.
    """
    n = len(times)
    state, rate, gap = np.full(n, -1.0), np.full(n, np.nan), np.full(n, 1e9)
    if not len(stroke_times):
        return state, rate, gap
    own = log_intervals(stroke_times)
    boundary = np.array([np.exp(_split(np.concatenate([earlier_log_intervals, own[:j]]))) for j in range(len(stroke_times))])
    for i, t in enumerate(times):
        j = int(np.searchsorted(stroke_times, t, side="right")) - 1
        if j < 0:
            continue
        gap[i] = t - stroke_times[j]
        if not np.isfinite(boundary[j]) or gap[i] > boundary[j]:
            continue
        a = j
        while a > 0 and stroke_times[a] - stroke_times[a - 1] <= boundary[j]:
            a -= 1
        if j - a >= 2:
            state[i] = 1.0
            rate[i] = 60.0 / np.median(np.diff(stroke_times[a:j + 1]))
    return state, rate, gap


def log_intervals(stroke_times: np.ndarray) -> np.ndarray:
    """Logarithms of the inter-stroke intervals."""
    return np.log(np.maximum(np.diff(stroke_times), 1e-3))


# ---- speech and visibility

def keywords_said(speech: list, times: np.ndarray) -> dict:
    """Per keyword group, a signal that is true from the step at which the rescuer has said it."""
    return {name: np.array([1.0 if any(end <= t and re.search(pattern, text, re.I) for end, text in speech) else -1.0
                            for t in times])
            for name, pattern in KEYWORDS.items()}


def out_of_view(visibility: Optional[tuple], times: np.ndarray) -> np.ndarray:
    """Share of the last four seconds in which the rescuer was not detected, per step."""
    if visibility is None:
        return np.zeros(len(times))
    t, visible = np.asarray(visibility[0], float), np.asarray(visibility[1], bool)
    out = np.zeros(len(times))
    for i, x in enumerate(times):
        recent = (t > x - 4) & (t <= x)
        if recent.any():
            out[i] = 1.0 - visible[recent].mean()
    return out


# ---- calibration

class Calibrator:
    """Maps a model's probabilities to ranks, without labels.

    A probability is replaced by its rank among all answers of the same kind that the model has
    given on this stream so far. On the first steps of a stream this rank is poorly determined, so
    the answers on the streams processed before enter as a prior. The weight of the prior, in
    steps of the current stream, is Buehlmann's credibility constant: the variance of the answers
    between the steps of a stream over their variance between streams, estimated from the streams
    processed before.
    """

    def __init__(self):
        self._earlier: list[np.ndarray] = []

    def _prior_weight(self) -> float:
        streams = [m for m in self._earlier if len(m) >= 2]
        if len(streams) < 2:
            return 0.0
        pooled = np.concatenate([m.ravel() for m in streams])
        pooled = pooled[~np.isnan(pooled)]
        within_sum = between_sum = 0.0
        for x in np.quantile(pooled, np.linspace(0.1, 0.9, 9)):
            # share of a step's answers below the decile, per step of every stream
            shares = []
            for m in streams:
                answered = (~np.isnan(m)).sum(1)
                below = ((np.nan_to_num(m, nan=np.inf) < x) + 0.5 * (m == x)).sum(1)
                shares.append((below / np.maximum(answered, 1))[answered > 0])
            shares = [v for v in shares if len(v) >= 2]
            if len(shares) < 2:
                continue
            sizes = np.array([len(v) for v in shares], float)
            means = np.array([v.mean() for v in shares])
            total = sizes.sum()
            within = sum(((v - v.mean()) ** 2).sum() for v in shares) / (total - len(shares))
            grand = (sizes * means).sum() / total
            between = ((sizes * (means - grand) ** 2).sum() - (len(shares) - 1) * within) / (total - (sizes ** 2).sum() / total)
            within_sum += within
            between_sum += max(between, 0.0)
        return within_sum / between_sum if between_sum > 0 else np.inf

    def __call__(self, answers: dict) -> dict:
        """Calibrate the answers of one stream.

        Args:
            answers: Probability per step for each question, each of shape ``(n,)``.

        Returns:
            The rank of every answer, in ``[0, 1]``; 0 where there is no answer.
        """
        keys = sorted(answers, key=str)
        own = np.stack([answers[k] for k in keys], 1)  # steps x questions
        prior = np.concatenate([m.ravel() for m in self._earlier] or [np.zeros(0)])
        prior = np.sort(prior[~np.isnan(prior)])
        weight = self._prior_weight()
        out = np.zeros(own.shape)
        for t in range(len(own)):
            past = own[: t + 1].ravel()
            past = past[~np.isnan(past)]
            for j in range(own.shape[1]):
                x = own[t, j]
                if np.isnan(x):
                    continue
                rank = (past < x).mean() + 0.5 * (past == x).mean()
                if len(prior):
                    in_prior = (np.searchsorted(prior, x, "left") + np.searchsorted(prior, x, "right")) / (2 * len(prior))
                    rank = in_prior if np.isinf(weight) else (weight * in_prior + (t + 1) * rank) / (weight + t + 1)
                out[t, j] = rank
        self._earlier.append(own)
        return {k: out[:, j] for j, k in enumerate(keys)}
