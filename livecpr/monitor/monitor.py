"""MONITOR: the rubric as formulas of past-time temporal logic, checked on a stream as it arrives.

Each rubric item is one formula over the evidence of the stream. The formula is evaluated causally
at every decision step with interval semantics, and the score of the item is the lower bound of
its robustness: what the evidence supports once everything uncertain is counted against the alarm.
An item is raised while its score is positive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from livecpr.data.rubric import Rubric
from livecpr.evaluation.protocol import Prediction
from livecpr.monitor import tracker
from livecpr.monitor.evidence import (Calibrator, Evidence, compression_runs, keywords_said, log_intervals,
                                      out_of_view, strokes)
from livecpr.monitor.logic import (AND, NOT, OR, Interval, discount, first, lower, midpoint, once, previous,
                                   robustness, smooth)

ALARM_SECONDS = 10.0
"""How long an alarm persists after the moment that triggers it: the response window of the protocol."""
IGNORANCE_WEIGHT = 0.5
"""Share of an answer's uncertainty ``1 - |2p - 1|`` that is carried as ignorance."""
DIRECT_JUDGEMENT_WEIGHT = 0.05
"""Weight of the model's own judgement of an item, which orders items that their formulas tie."""
RATE_RANGE = (100.0, 120.0)
SEVERITY_STEP = 3.0
"""Offset between severity tiers; any value above the largest positive score gives the same order."""
PRE_COMPRESSION_ORDER = ("scene_check", "tap_shoulders", "call_help", "check_breathing", "compressions")


@dataclass(frozen=True)
class Program:
    """How one rubric item is checked.

    Attributes:
        scope: ``deadline`` (a step that must be done before another begins), ``persistent`` (a
            property of ongoing compressions) or ``event`` (a discrete action).
        predicate: The step predicate that shows the item's step being performed, if any.
        before: For a deadline item, the step whose first appearance passes the deadline.
        keyword: Keyword group whose utterance counts as performing a spoken step.
    """

    scope: str
    predicate: Optional[str] = None
    before: Optional[str] = None
    keyword: Optional[str] = None


PROGRAMS = {
    1: Program("deadline", "scene_check", "tap_shoulders", "scene"),
    2: Program("deadline", "tap_shoulders", "check_breathing", "responsive"),
    3: Program("deadline", "call_help", "check_breathing", "call"),
    4: Program("deadline", "check_breathing", "compressions", "breath"),
    5: Program("deadline", "pulse_neck", "compressions", "pulse"),
    6: Program("event"),
    7: Program("deadline", "check_cspine", "compressions"),
    8: Program("deadline", "position_patient", "compressions"),
    9: Program("deadline", "expose_chest", "compressions"),
    10: Program("persistent"),
    11: Program("persistent"),
    12: Program("persistent"),
    13: Program("persistent"),
    14: Program("persistent"),
    15: Program("persistent"),
    16: Program("persistent"),
    17: Program("event"),
    18: Program("deadline", "clear_mouth", "rescue_breath"),
    19: Program("deadline", "head_tilt", "rescue_breath"),
    20: Program("event", "rescue_breath"),
    21: Program("event"),
    22: Program("deadline", "defib_handle", "pads_on_chest"),
    23: Program("event", "pads_on_chest"),
    24: Program("deadline", "defib_handle", "shock"),
    25: Program("deadline", "clear_people", "shock", "clear"),
    26: Program("event", "shock"),
    27: Program("deadline"),
    28: Program("event", "reassess"),
    29: Program("event", "post_care"),
    30: Program("event"),
}
"""The program of every rubric item, by item number."""


class Monitor:
    """Checks streams against the rubric, one after the other.

    The monitor is causal: the scores at a step depend on the evidence up to that step only. It
    keeps the model's answers on the streams it has checked, as the prior of its calibration, so
    the streams should be passed in a fixed order.

    Args:
        rubric: The rubric of the dataset, for the severity of the items.

    Example:
        >>> monitor = Monitor(dataset.rubric)
        >>> predictions = {e.sid: monitor.verify(e) for e in evidence_in_order}
        >>> benchmark.evaluate(predictions, threshold=0.0, latency=latency)
    """

    def __init__(self, rubric: Rubric):
        self.rubric = rubric
        self._rank_predicates = Calibrator()
        self._rank_judgements = Calibrator()
        self._log_intervals: list[np.ndarray] = []

    def verify(self, evidence: Evidence) -> Prediction:
        """Score every rubric item at every decision step of one stream.

        Args:
            evidence: The evidence of the stream.

        Returns:
            Scores per rubric item; an item is raised while its score is positive.
        """
        T, n = evidence.times, len(evidence.times)
        missing = np.full(n, np.nan)
        answers = evidence.predicates
        judged = {item: evidence.judgements.get(item, missing) for item in PROGRAMS}
        A = self._rank_predicates(answers)
        Q = self._rank_judgements(judged)

        stroke_times = strokes(evidence.motion, evidence.frame_rate)
        earlier = np.concatenate(self._log_intervals or [np.zeros(0)])
        measured, rate, gap = compression_runs(stroke_times, T, earlier)
        if len(stroke_times) > 1:
            self._log_intervals.append(log_intervals(stroke_times))
        said = keywords_said(evidence.speech, T)

        # the procedure state replaces the single answers as evidence that a step is under way
        posterior = tracker.step_posterior(A, measured > 0)
        self.states = tracker.state_sequence(posterior)
        seen = {a: robustness(A[a] - 0.9, 0.1) for a in A}
        for predicate, code in tracker.STEP_OF_PREDICATE.items():
            if predicate in seen:
                seen[predicate] = tracker.state_signal(posterior, code)
        in_compressions = tracker.state_signal(posterior, tracker.COMPRESSIONS)

        # ignorance: the rescuer out of view, an undecided answer, or an answer that the measurement contradicts
        hidden = out_of_view(evidence.visibility, T)
        undecided = lambda p: IGNORANCE_WEIGHT * (1 - np.abs(2 * np.nan_to_num(p, nan=0.5) - 1))
        ignorance = {a: np.maximum(hidden, undecided(answers[a])) for a in A}
        seen["compressions"] = OR(measured, in_compressions)
        seen = {a: discount(seen[a], ignorance[a]) for a in A}
        wrong = {item: discount(robustness(Q[item] - 0.5, 0.5), np.maximum(hidden, undecided(judged[item])))
                 for item in PROGRAMS}
        contradicted = np.abs((measured > 0).astype(float) - np.nan_to_num(answers["compressions"], nan=0.5))
        measured = discount(measured, np.maximum(hidden, contradicted))
        seen["compressions"] = OR(measured, seen["compressions"])
        started = once(measured)
        compressions = AND(measured, in_compressions)  # the procedure state can only veto the measurement

        scores = {}
        for item, program in PROGRAMS.items():
            a = program.predicate
            if program.scope == "deadline" and program.before:
                phi = self._deadline(program, seen, wrong[item], said, n)
            elif program.scope == "persistent":
                phi = self._persistent(item, wrong[item], compressions, rate)
            elif item == 6:
                phi = self._assessment_duration(seen, T)
            elif item == 17:
                phi = self._interruption(seen, started, gap, wrong[item])
            elif item == 21:
                phi = self._ratio(compressions, stroke_times, wrong[item], T)
            elif item == 27:
                # 8 to 18 s after the first shock, without compressions in the last 10 s
                phi = AND(once(first(seen["shock"]), 8, 18), NOT(once(compressions, 0, 10)))
            elif item == 30:
                phi = self._order(seen, n)
            elif item == 28:
                phi = AND(wrong[item], once(seen[a], 0, 4))
            else:
                # an execution mistake can occur only while its step is performed
                performed = once(discount(robustness(A[a] - 0.5, 0.5), ignorance[a]), 0, 4)
                phi = AND(performed, wrong[item])
            score = lower(smooth(phi + DIRECT_JUDGEMENT_WEIGHT * wrong[item]))
            # of the items raised, a more severe one ranks first; within a tier, the stronger evidence
            scores[item] = np.where(score > 0, score + SEVERITY_STEP * self.rubric.items[item].rank, score)
        return Prediction(T, scores)

    # ---- programs

    def _deadline(self, program: Program, seen: dict, wrong, said: dict, n: int):
        """An omitted step: the next step begins and this one has not been done or said."""
        parts = [once(seen[program.predicate])]
        if program.keyword:
            parts.append(said[program.keyword])
        done = OR(*parts)
        passed = first(seen[program.before])
        omitted = AND(passed, NOT(previous(done)))
        if midpoint(passed)[0] > 0:
            # observation began after the deadline: the step may have been done unseen
            omitted = Interval(np.full(n, -1.0), Interval.of(omitted).hi)
        phi = once(omitted, 0, ALARM_SECONDS)
        # the omission stays correctable while the step that passed the deadline lasts
        omitted = Interval.of(omitted)
        phi = Interval(self._hold(omitted.lo, phi.lo), self._hold(omitted.hi, phi.hi))
        return OR(phi, AND(wrong, once(seen[program.predicate], 0, 4)))  # or the step is performed poorly

    def _hold(self, omitted: np.ndarray, alarm: np.ndarray) -> np.ndarray:
        """Keep an alarm raised while the procedure stays in the state in which it was raised."""
        held = np.full(len(alarm), -1.0)
        state = None
        for i in range(len(alarm)):
            if omitted[i] > 0:
                state = self.states[i]
                held[i] = omitted[i]
            elif state is not None and self.states[i] == state:
                held[i] = max(alarm[i], 0.5)
            else:
                state = None
        return np.maximum(alarm, held)

    def _persistent(self, item: int, wrong, compressions, rate: np.ndarray):
        """A property of ongoing compressions; the rate is measured where enough strokes are seen."""
        if item == 13:
            centre, half = sum(RATE_RANGE) / 2, (RATE_RANGE[1] - RATE_RANGE[0]) / 2
            outside = robustness(np.abs(rate - centre) - half, 20)
            measurable = np.isfinite(outside)
            wrong = Interval(np.where(measurable, np.nan_to_num(outside, nan=-1.0), wrong.lo),
                             np.where(measurable, np.nan_to_num(outside, nan=-1.0), wrong.hi))
        return AND(compressions, wrong)

    def _assessment_duration(self, seen: dict, T: np.ndarray):
        """A breathing check shorter than 5 s or longer than 10 s, judged at the first step after it has ended."""
        n = len(T)
        checking = midpoint(seen["check_breathing"]) > 0
        e = np.full(n, -1.0)
        i = 0
        while i < n:
            if checking[i]:
                j = i
                while j + 1 < n and checking[j + 1]:
                    j += 1
                duration = T[j] - T[i] + 4
                if j + 1 < n:
                    e[j + 1] = robustness(max(5 - duration, duration - 10), 5)
                i = j + 1
            else:
                i += 1
        return once(e, 0, ALARM_SECONDS)

    def _interruption(self, seen: dict, started, gap: np.ndarray, wrong):
        """More than 10 s without a stroke after compressions have started, except for analysis and shock."""
        permitted = once(OR(seen["clear_people"], seen["shock"]), 0, 3)
        return OR(AND(started, robustness(gap - 10, 10), NOT(permitted)), AND(started, wrong))

    def _ratio(self, compressions, stroke_times: np.ndarray, wrong, T: np.ndarray):
        """A compression cycle whose stroke count is not 30, judged at the first step after it has ended."""
        n = len(T)
        on = midpoint(compressions) > 0
        judged = midpoint(wrong)
        e = np.full(n, -1.0)
        i = 0
        while i < n:
            if on[i]:
                j = i
                while j + 1 < n and on[j + 1]:
                    j += 1
                count = ((stroke_times >= T[i] - 3) & (stroke_times <= T[j])).sum()
                if j + 1 < n:
                    e[j + 1] = max(robustness(abs(count - 30) - 2, 5), judged[j + 1])
                i = j + 1
            else:
                i += 1
        return once(e, 0, ALARM_SECONDS)

    def _order(self, seen: dict, n: int):
        """A step before compressions that first appears after a later one was already seen."""
        phi = np.full(n, -1.0)
        for k, earlier in enumerate(PRE_COMPRESSION_ORDER):
            for later in PRE_COMPRESSION_ORDER[k + 1:]:
                phi = OR(phi, once(AND(first(seen[earlier]), previous(once(seen[later]))), 0, ALARM_SECONDS))
        return phi
