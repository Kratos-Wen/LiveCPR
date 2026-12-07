import numpy as np

from livecpr.monitor.logic import AND, NOT, OR, Interval, discount, first, once, previous, smooth


def test_point_semantics():
    x = np.array([-1.0, 0.5, -0.2, 1.0])
    y = np.array([0.3, -0.4, 0.6, 0.2])
    assert np.array_equal(AND(x, y), np.minimum(x, y))
    assert np.array_equal(OR(x, y), np.maximum(x, y))
    assert np.array_equal(NOT(x), -x)


def test_negation_swaps_the_bounds():
    x = Interval([-0.5, 0.2], [0.1, 0.9])
    assert np.array_equal((-x).lo, [-0.1, -0.9])
    assert np.array_equal((-x).hi, [0.5, -0.2])


def test_discount_widens_towards_ignorance():
    x = discount(np.array([0.6]), 0.5)
    assert np.allclose([x.lo[0], x.hi[0]], [-0.2, 0.8])
    total = discount(np.array([0.6]), 1.0)
    assert np.allclose([total.lo[0], total.hi[0]], [-1.0, 1.0])


def test_once_looks_back_only():
    x = np.array([-1.0, 1.0, -1.0, -1.0, -1.0, -1.0])
    assert np.array_equal(once(x), [-1, 1, 1, 1, 1, 1])
    assert np.array_equal(once(x, 0, 4), [-1, 1, 1, 1, -1, -1])  # steps are two seconds apart
    assert np.array_equal(once(x, 4, 8), [-1, -1, -1, 1, 1, 1])


def test_first_holds_at_the_first_occurrence_only():
    x = np.array([-1.0, 1.0, 1.0, -1.0, 1.0])
    assert np.array_equal(first(x) > 0, [False, True, False, False, False])


def test_previous_and_smooth():
    x = np.array([1.0, -1.0, 1.0])
    assert np.array_equal(previous(x), [-1, 1, -1])
    assert np.allclose(smooth(x), [1.0, 0.0, 0.5])
