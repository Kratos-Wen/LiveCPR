"""Ground truth of one test stream: the mistakes that are open, and where an item cannot be judged.

A mistake is *open* from the moment it becomes visible in the test camera until the rescuer has
fixed it or, at the latest, until it can no longer be corrected. The end of this correctable
interval follows from the action phases of the recording.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field

import numpy as np

from livecpr.data.dataset import BACKGROUND, COMPRESSIONS, SHOCK, Recording
from livecpr.data.rubric import RATE_ITEM, Rubric

PHASE_TOLERANCE = 2.0
"""Tolerance of the annotated phase boundaries, in seconds."""
MIN_RUN_STROKES = 8
MAX_STROKE_GAP = 1.5
RATE_RANGE = (100.0, 120.0)
"""Recommended compression rate, per minute."""


@dataclass
class Mistake:
    """One scored mistake: the events of one action that belong together.

    Attributes:
        action: Corrective action that addresses the mistake.
        severity: 2 critical, 1 important: the most severe of its items.
        intervals: Open intervals ``(start, end)`` of its events. The mistake is open during each
            of them and not between them.
    """

    action: str
    severity: int = 0
    intervals: list = field(default_factory=list)

    def is_open(self, t: float) -> bool:
        """Whether the mistake is open at time ``t``."""
        return any(a <= t <= b for a, b in self.intervals)


@dataclass
class CompressionRun:
    """An uninterrupted sequence of counted strokes.

    Attributes:
        start, end: Time of the first and the last stroke.
        rate: Compressions per minute, with occluded time left out.
        out_of_range: Whether the rate lies outside the recommended range.
    """

    start: float
    end: float
    rate: float
    out_of_range: bool


def compression_cycles(recording: Recording) -> list[tuple[float, float]]:
    """Maximal spans of the compression phase, merging phases that follow each other directly."""
    cycles: list[list[float]] = []
    for start, end, code in recording.phases:
        if code != COMPRESSIONS:
            continue
        if cycles and abs(cycles[-1][1] - start) < 1e-6:
            cycles[-1][1] = end
        else:
            cycles.append([start, end])
    return [(a, b) for a, b in cycles]


def correctable_until(recording: Recording, t: float, code: str) -> float:
    """End of the correctable interval of a mistake that becomes visible at time ``t``.

    Args:
        recording: The recording, for its action phases.
        t: Time at which the mistake becomes visible.
        code: ``C`` end of the compression cycle that contains ``t`` (the start of the next cycle
            if ``t`` lies between cycles), ``R`` start of the next compression cycle, ``S`` onset of
            the next shock phase, ``P`` end of the step under way at or after ``t``.

    Returns:
        The end of the interval in seconds; the end of the recording if the phases give none.
    """
    if code == "C":
        cycles = compression_cycles(recording)
        for start, end in cycles:
            if start <= t < end:
                return end
        later = [start for start, _ in cycles if start >= t]
    elif code == "R":
        later = [start for start, _ in compression_cycles(recording) if start > t]
    elif code == "S":
        later = [start for start, _, phase in recording.phases if phase == SHOCK and start > t]
    elif code == "P":
        later = [end for start, end, phase in recording.phases if start >= t - PHASE_TOLERANCE and phase != BACKGROUND]
    else:
        raise ValueError(f"unknown correctable-interval code {code!r}")
    return later[0] if later else recording.duration


def compression_runs(recording: Recording, verified_only: bool = True) -> list[CompressionRun]:
    """Compression runs of a recording, from its counted strokes.

    A run is a sequence of at least eight strokes without a gap of more than 1.5 s. A gap that
    falls into an annotated occlusion does not end the run; the occluded time is left out of its rate.

    Args:
        recording: The recording.
        verified_only: Use only segments whose strokes an annotator counted or reviewed.
    """
    runs = []
    for segment in recording.compressions:
        if verified_only and not segment["verified"]:
            continue
        occlusions = segment["occlusions"]
        current: list[float] = []
        for t in sorted(segment["strokes"]) + [float("inf")]:
            hidden_gap = any(a - 1.0 <= current[-1] and t <= b + 1.0 for a, b in occlusions) if current else False
            if current and t - current[-1] > MAX_STROKE_GAP and not hidden_gap:
                if len(current) >= MIN_RUN_STROKES:
                    hidden = sum(max(0.0, min(b, current[-1]) - max(a, current[0])) for a, b in occlusions)
                    rate = 60 * (len(current) - 1) / max(current[-1] - current[0] - hidden, 1e-6)
                    runs.append(CompressionRun(current[0], current[-1], rate, not RATE_RANGE[0] <= rate <= RATE_RANGE[1]))
                current = []
            current.append(t)
    return runs


class StreamTruth:
    """Everything the protocol needs to score one test stream.

    Args:
        recording: The recording; its benchmark camera is the test stream.
        rubric: The rubric of the dataset.
        scored_items: Items that are scored under the chosen standard.

    Attributes:
        mistakes: The scored mistakes of the stream (the compression rate excluded).
        runs: Compression runs for the rate channel.
    """

    def __init__(self, recording: Recording, rubric: Rubric, scored_items: set[int]):
        self.recording = recording
        self.rubric = rubric
        self.camera = recording.benchmark_camera
        self._windows = [w for w in recording.not_judgeable if w.applies_to(self.camera)]
        self._marks = [(item, t) for item, camera, t in recording.not_visible_marks if camera == self.camera]

        # events that can be observed from the test camera, with the structural end of their interval
        observed = []
        for event in recording.events:
            if not event.observable_from(self.camera):
                continue
            start = event.visible[self.camera]
            end = correctable_until(recording, start, rubric.items[event.item].correctable_until)
            if any(a <= end and start <= b for a, b in self._limits(event.item)):
                continue  # the item cannot be judged there
            observed.append((event, start, end))
        self._observed = observed

        self.mistakes = self._group(scored_items)
        self.runs = compression_runs(recording) if RATE_ITEM in scored_items else []

    def _limits(self, item: int, reasons: tuple = ("not_visible", "no_ground_truth")) -> list[tuple[float, float]]:
        return [w.limits for w in self._windows if w.item == item and w.reason in reasons]

    def _group(self, scored_items: set[int]) -> list[Mistake]:
        """Merge the events of an action into mistakes.

        Events of a deadline item form one mistake per recording, events of an action that is
        judged per compression cycle form one mistake per cycle, and all others one per step.
        """
        recording, rubric = self.recording, self.rubric
        cycles = [(a, b) for a, b, code in recording.phases if code == COMPRESSIONS]
        onsets = [a for a, _, _ in recording.phases]
        groups: dict[tuple, Mistake] = {}
        for event, start, end in self._observed:
            if event.item == RATE_ITEM or event.item not in scored_items:
                continue
            if event.fixed and event.fix_time is not None and event.fix_time > start:
                end = min(end, event.fix_time)  # a mistake the rescuer has fixed is no longer open
            item = rubric.items[event.item]
            action = rubric.action_of[event.item]
            if item.scope == "deadline":
                key = (action, "recording")
            elif rubric.grouped_by[action] == "cycle" and cycles:
                distance = [0.0 if a <= start <= b else min(abs(start - a), abs(start - b)) for a, b in cycles]
                key = (action, "cycle", int(np.argmin(distance)))
            else:
                key = (action, "step", bisect.bisect_right(onsets, start))
            mistake = groups.setdefault(key, Mistake(action))
            mistake.intervals.append((start, end))
            mistake.severity = max(mistake.severity, item.rank)
        return list(groups.values())

    def unjudgeable(self, item: int, times: np.ndarray, reasons: tuple = ("not_visible", "no_ground_truth")) -> np.ndarray:
        """Boolean mask over ``times``: where the item cannot be judged on this stream.

        Args:
            item: Rubric item.
            times: Time steps in seconds.
            reasons: Which reasons to include. ``no_ground_truth`` alone gives the spans in which
                neither labels nor outputs are scored.
        """
        times = np.asarray(times, float)
        mask = np.zeros(len(times), bool)
        for a, b in self._limits(item, reasons):
            mask |= (times >= a) & (times <= b)
        if "not_visible" in reasons:
            visible = [(start, end) for event, start, end in self._observed if event.item == item]
            code = self.rubric.items[item].correctable_until
            for mark_item, t in self._marks:
                if mark_item != item:
                    continue
                end = max(correctable_until(self.recording, t, code), t + 2.0)
                span = (times >= t) & (times <= end)
                for a, b in visible:
                    span &= ~((times >= a) & (times <= b))
                mask |= span
        return mask
