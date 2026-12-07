import numpy as np
import pytest

from livecpr.data.rubric import Item
from livecpr.models.queries import PREDICATE_QUERY
from livecpr.monitor import PROGRAMS, Evidence, Monitor, tracker
from livecpr.monitor.evidence import Calibrator, compression_runs, strokes


class _Rubric:
    items = {i: Item(i, f"item {i}", "important", p.scope, "P", frozenset()) for i, p in PROGRAMS.items()}


def _evidence(sid="a", steps=40, seed=0):
    rng = np.random.default_rng(seed)
    times = 4.0 + 2.0 * np.arange(steps)
    t = np.arange(0, times[-1], 1 / 25)
    motion = (t, np.sin(2 * np.pi * 1.8 * t) * (t > 20))  # compressions at 108 per minute from 20 s on
    return Evidence(sid, times, {name: rng.random(steps) for name in PREDICATE_QUERY.names},
                    {item: rng.random(steps) for item in PROGRAMS}, motion, None, [(6.0, "the scene is safe")], 25.0)


def test_transition_rows_are_distributions():
    assert np.allclose(tracker.transition_matrix().sum(1), 1.0)


def test_strokes_follow_the_motion():
    t = np.arange(0, 30, 1 / 25)
    found = strokes((t, np.sin(2 * np.pi * 1.8 * t)))
    assert 100 < 60 / np.median(np.diff(found)) < 116


def test_runs_report_rate_and_gap():
    found = np.arange(10, 30, 0.55)
    times = np.arange(4.0, 40.0, 2.0)
    state, rate, gap = compression_runs(found, times, np.log(np.r_[np.full(50, 0.55), np.full(5, 8.0)]))
    during = (times > 14) & (times < 29)
    assert (state[during] > 0).all() and np.allclose(rate[during], 60 / 0.55)
    assert state[-1] < 0 and gap[-1] > 5


def test_calibrator_returns_ranks():
    answers = {"a": np.array([0.1, 0.9, 0.5]), "b": np.array([0.2, np.nan, 0.5])}
    ranks = Calibrator()(answers)
    assert all(((0 <= r) & (r <= 1)).all() for r in ranks.values())
    assert ranks["b"][1] == 0 and ranks["a"][1] > ranks["a"][0]


def test_monitor_scores_every_item():
    prediction = Monitor(_Rubric()).verify(_evidence())
    assert set(prediction.scores) == set(PROGRAMS)
    assert all(s.shape == prediction.times.shape and np.isfinite(s).all() for s in prediction.scores.values())


@pytest.mark.parametrize("item", list(PROGRAMS))
def test_scores_do_not_depend_on_later_steps(item):
    full = _evidence()
    k = 25
    t1 = full.times[k - 1]
    keep = full.motion[0] <= t1
    part = Evidence("a", full.times[:k], {a: v[:k] for a, v in full.predicates.items()},
                    {i: v[:k] for i, v in full.judgements.items()}, (full.motion[0][keep], full.motion[1][keep]), None, full.speech, 25.0)
    a = Monitor(_Rubric()).verify(full).scores[item][:k]
    b = Monitor(_Rubric()).verify(part).scores[item]
    assert np.allclose(a, b)
