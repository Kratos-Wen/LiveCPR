"""The scoring protocol: from a system's scores to reminders, and from reminders to metrics.

At every time step a system scores each corrective action. An action is *raised* while its score
exceeds the system's threshold. When the system may speak, it names the highest-scored raised action
that it has not yet named during the current raise, and then stays silent for the response window.
A reminder is correct if a mistake of its action is open at the moment it is delivered.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np

from livecpr.data.dataset import Dataset
from livecpr.data.rubric import RATE_ITEM
from livecpr.evaluation.metrics import area_under_precision_recall, auroc
from livecpr.evaluation.truth import StreamTruth

RATE_ACTION = "rate"
CRITICAL, IMPORTANT = 2, 1
THRESHOLD_QUANTILES = np.r_[np.linspace(0.30, 0.99, 47), 0.9925, 0.995, 0.9965, 0.998, 0.999, 0.9995]
"""Quantiles of a system's scores at which its precision-recall curve is traced."""


@dataclass
class Prediction:
    """Output of a system on one stream.

    Attributes:
        times: Time steps in seconds at which the system decided, shape ``(n,)``.
        scores: Score per time step, either for each corrective action (keys are action names) or
            for each rubric item (keys are item numbers). ``nan`` marks a step without a score.
    """

    times: np.ndarray
    scores: Mapping

    def __post_init__(self):
        self.times = np.asarray(self.times, float)
        self.scores = {k: np.asarray(v, float) for k, v in self.scores.items()}
        for name, values in self.scores.items():
            if values.shape != self.times.shape:
                raise ValueError(f"scores of {name!r} have shape {values.shape}, expected {self.times.shape}")

    @property
    def per_item(self) -> bool:
        """Whether the scores are given per rubric item rather than per action."""
        return all(isinstance(k, (int, np.integer)) for k in self.scores)


class Benchmark:
    """Scores systems on a dataset under one standard.

    Args:
        dataset: The recordings to score on.
        standard: Standard that says which items count: ``consensus`` (default), ``hospital``,
            ``cn_public``, ``aha_provider`` or ``aha_lay``.
        window: Response window W in seconds: the silence after a reminder.

    Example:
        >>> benchmark = Benchmark(Dataset("LiveCPR"))
        >>> result = benchmark.evaluate(predictions, threshold=0.0, latency=0.5)
        >>> result["recall_critical"], result["precision"]
    """

    def __init__(self, dataset: Dataset, standard: str = "consensus", window: float = 10.0):
        self.dataset = dataset
        self.rubric = dataset.rubric
        self.window = window
        self.items = self.rubric.scored_items(standard)
        self.actions = self.rubric.scored_actions(standard)
        self.truth: dict[str, StreamTruth] = {}
        for recording in dataset:
            self.truth[recording.sid] = StreamTruth(recording, self.rubric, self.items)
        self.minutes = sum(r.duration for r in dataset) / 60
        self.mistakes = {
            CRITICAL: sum(m.severity == CRITICAL for t in self.truth.values() for m in t.mistakes),
            IMPORTANT: sum(m.severity == IMPORTANT for t in self.truth.values() for m in t.mistakes),
        }
        # actions that hold an item of a tier, for the tier-wise average precision
        self._tier_actions = {
            tier: {a for a, items in self.actions.items()
                   if a != RATE_ACTION and any(self.rubric.items[i].rank == tier for i in items)}
            for tier in (CRITICAL, IMPORTANT)
        }

    # ---- from a system's output to action scores

    def action_scores(self, predictions: Mapping[str, Prediction], tier: Optional[int] = None) -> dict:
        """Scores per action on each stream, with the spans without ground truth removed.

        Item scores are reduced to their action by the maximum over its scored items. A score is
        dropped (set to ``nan``) where no ground truth exists for the item, or for all scored items
        of the action. With ``tier``, item scores are reduced over the items of that tier only.
        """
        out = {}
        for sid, prediction in predictions.items():
            if sid not in self.truth:
                continue
            truth, times = self.truth[sid], prediction.times
            scores = {}
            if prediction.per_item:
                for action, items in self.actions.items():
                    if tier is not None:
                        items = {i for i in items if i != RATE_ITEM and self.rubric.items[i].rank == tier}
                    stack = []
                    for i in sorted(items):
                        if i in prediction.scores:
                            hidden = truth.unjudgeable(i, times, ("no_ground_truth",))
                            stack.append(np.where(hidden, np.nan, prediction.scores[i]))
                    if stack:
                        with np.errstate(all="ignore"):
                            scores[action] = _nanmax(np.stack(stack))
            else:
                for action, items in self.actions.items():
                    if action not in prediction.scores:
                        continue
                    hidden = np.logical_and.reduce(
                        [truth.unjudgeable(i, times, ("no_ground_truth",)) for i in sorted(items)])
                    scores[action] = np.where(hidden, np.nan, prediction.scores[action])
            out[sid] = (times, scores)
        return out

    # ---- reminders and their verdicts

    def _run(self, scores: dict, threshold: float, latency: float, tier: Optional[int] = None) -> dict:
        """Apply the decision rule and count correct, redundant and false reminders."""
        reminders = correct = redundant = 0
        caught = set()
        for sid, (times, by_action) in scores.items():
            mistakes = self.truth[sid].mistakes
            raised, raise_id = {}, {}
            for action, s in by_action.items():
                if action == RATE_ACTION or (tier is not None and action not in self._tier_actions[tier]):
                    continue
                on = np.isfinite(s) & (s > threshold)
                raised[action] = (on, s)
                raise_id[action] = np.cumsum(on & ~np.r_[False, on[:-1]])  # a raise: a run of steps above the threshold
            last_named: dict[int, float] = {}
            spoke = -np.inf
            named = set()
            for j, t in enumerate(times):
                if t + latency - spoke < self.window:
                    continue
                best = None
                for action, (on, s) in raised.items():
                    if on[j] and (action, raise_id[action][j]) not in named and (best is None or s[j] > best[0]):
                        best = (s[j], action)
                if best is None:
                    continue
                action = best[1]
                named.add((action, raise_id[action][j]))
                spoke = delivered = t + latency
                hit = [i for i, m in enumerate(mistakes) if m.action == action and m.is_open(delivered)]
                if tier is not None:
                    if hit and not any(mistakes[i].severity == tier for i in hit):
                        continue  # correct for the other tier only: not counted in this tier
                    hit = [i for i in hit if mistakes[i].severity == tier]
                reminders += 1
                if hit:
                    if all(i in last_named and delivered - last_named[i] < self.window for i in hit):
                        redundant += 1
                    else:
                        correct += 1
                        caught.update((sid, i) for i in hit)
                    for i in hit:
                        last_named[i] = delivered
        by_tier = {CRITICAL: 0, IMPORTANT: 0}
        for sid, i in caught:
            by_tier[self.truth[sid].mistakes[i].severity] += 1
        total = sum(self.mistakes.values()) if tier is None else self.mistakes[tier]
        return {
            "recall": len(caught) / max(total, 1),
            "recall_critical": by_tier[CRITICAL] / self.mistakes[CRITICAL] if self.mistakes[CRITICAL] else float("nan"),
            "recall_important": by_tier[IMPORTANT] / self.mistakes[IMPORTANT] if self.mistakes[IMPORTANT] else float("nan"),
            "precision": correct / max(reminders - redundant, 1),
            "reminders_per_minute": reminders / self.minutes,
            "reminders": reminders,
            "correct": correct,
            "detected": len(caught),
        }

    def _average_precision(self, predictions, threshold: float, latency: float, tier: int) -> float:
        """Area under the precision-recall curve of one tier, traced by a threshold on the scores."""
        scores = self.action_scores(predictions, tier)
        scores = {sid: (t, {a: s for a, s in by.items() if a in self._tier_actions[tier]}) for sid, (t, by) in scores.items()}
        values = [s[np.isfinite(s)] for _, by in scores.values() for a, s in by.items() if a != RATE_ACTION]
        values = np.concatenate(values) if values else np.zeros(0)
        if not len(values):
            return float("nan")
        thresholds = list(np.unique(np.quantile(values, THRESHOLD_QUANTILES))) + [threshold]
        points = [self._run(scores, th, latency, tier) for th in thresholds]
        return area_under_precision_recall([(p["recall"], p["precision"]) for p in points])

    def _rate_channel(self, scores: dict) -> float:
        """AUROC of the rate action's score for flagging compression runs outside the recommended rate."""
        flags, labels = [], []
        for sid, (times, by_action) in scores.items():
            if RATE_ACTION not in by_action:
                continue
            s = by_action[RATE_ACTION]
            for run in self.truth[sid].runs:
                inside = np.isfinite(s) & (times >= run.start) & (times <= run.end)
                flags.append(float(s[inside].max()) if inside.any() else -1e9)  # no score: not flagged
                labels.append(run.out_of_range)
        return auroc(flags, labels) if flags else float("nan")

    def evaluate(self, predictions: Mapping[str, Prediction], threshold: float = 0.0, latency: float = 0.0) -> dict:
        """Score one system.

        Args:
            predictions: The system's output per recording, keyed by ``sid``. Every recording of the
                dataset must be present.
            threshold: The system's own threshold: an action is raised while its score exceeds it.
            latency: The system's decision latency in seconds. A decision taken at time ``t`` is
                scored at ``t + latency``.

        Returns:
            Recall on critical, important and all mistakes, precision, reminders per minute, average
            precision per tier, and the AUROC of the rate channel.
        """
        missing = set(self.truth) - set(predictions)
        if missing:
            raise ValueError(f"predictions are missing for {len(missing)} recordings, e.g. {sorted(missing)[:3]}")
        scores = self.action_scores(predictions)
        result = self._run(scores, threshold, latency)
        result["ap_critical"] = self._average_precision(predictions, threshold, latency, CRITICAL)
        result["ap_important"] = self._average_precision(predictions, threshold, latency, IMPORTANT)
        result["auroc_rate"] = self._rate_channel(scores)
        return result


def _nanmax(stack: np.ndarray) -> np.ndarray:
    """Column-wise maximum that ignores ``nan`` and yields ``nan`` where every value is ``nan``."""
    empty = np.all(np.isnan(stack), axis=0)
    out = np.nanmax(np.where(np.isnan(stack), -np.inf, stack), axis=0)
    return np.where(empty, np.nan, out)
