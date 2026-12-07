"""Procedure-state tracking: a forward filter over the step order of the guideline.

The states are the fifteen steps of the procedure (codes ``A`` to ``O``, as in the action phases of
the dataset) and a rest state ``X``. Transitions follow the guideline order, with a geometric
penalty for skipped steps and a return to compressions after airway, breaths, shock and
reassessment. The filter is causal and uses no labels.
"""

from __future__ import annotations

import numpy as np

from livecpr.monitor.logic import STEP_SECONDS

STEP_ORDER = "ABCDEFGHIJKLMNO"
STATES = STEP_ORDER + "X"
INDEX = {code: i for i, code in enumerate(STATES)}
COMPRESSIONS = "G"

STEP_OF_PREDICATE = {
    "scene_check": "A", "tap_shoulders": "B", "shout_patient": "B", "call_help": "C",
    "check_breathing": "D", "pulse_neck": "D", "check_cspine": "E", "position_patient": "F",
    "expose_chest": "F", "hands_on_chest": "G", "clear_mouth": "H", "head_tilt": "I",
    "rescue_breath": "J", "defib_handle": "K", "pads_on_chest": "L", "clear_people": "M",
    "shock": "M", "reassess": "N", "post_care": "O",
}
"""The step that each step predicate gives evidence for."""

EXPECTED_SECONDS = {"A": 4, "B": 5, "C": 8, "D": 10, "E": 5, "F": 8, "G": 18, "H": 5, "I": 5, "J": 8,
                    "K": 20, "L": 15, "M": 10, "N": 10, "O": 30, "X": 10}
"""Expected duration of each state, which sets its probability of continuing."""
SHARPNESS = 2.0
SKIP_PENALTY = 0.4
REST_WEIGHT = 0.15
COMPRESSION_LIKELIHOOD_RATIO = 6.0


def _successors(code: str) -> list[str]:
    if code == "X":
        return list(STEP_ORDER)
    if code == "G":
        return ["H", "I", "J", "K", "N", "X", "O"]
    if code in "HIJ":
        return [c for c in "HIJ" if c > code] + ["G", "X"]
    if code == "M":
        return ["G", "N", "X"]
    if code == "N":
        return ["G", "K", "O", "X"]
    if code == "O":
        return ["X"]
    return list(STEP_ORDER[STEP_ORDER.index(code) + 1:]) + ["X"]


def transition_matrix() -> np.ndarray:
    """Transition probabilities between the states for one decision step."""
    matrix = np.zeros((len(STATES), len(STATES)))
    for code in STATES:
        stay = max(0.0, 1 - STEP_SECONDS / EXPECTED_SECONDS[code])
        matrix[INDEX[code], INDEX[code]] = stay
        successors = _successors(code)
        weights = []
        for nxt in successors:
            if nxt == "X":
                weights.append(REST_WEIGHT)
            elif code != "X" and nxt > code:
                weights.append(SKIP_PENALTY ** (STEP_ORDER.index(nxt) - STEP_ORDER.index(code) - 1))
            else:
                weights.append(1.0)
        weights = np.array(weights) / np.sum(weights)
        for nxt, w in zip(successors, weights):
            matrix[INDEX[code], INDEX[nxt]] += (1 - stay) * w
    return matrix


_TRANSITION = transition_matrix()


def step_posterior(ranks: dict, compressing: np.ndarray) -> np.ndarray:
    """Posterior over the procedure state at every step.

    Args:
        ranks: Calibrated rank per step predicate, each of shape ``(n,)``.
        compressing: Boolean array: measured compressions are in progress.

    Returns:
        Array of shape ``(n, 16)`` with one row per step and one column per state of ``STATES``.
    """
    n = len(compressing)
    evidence = {code: np.zeros(n) for code in STEP_ORDER}
    for predicate, code in STEP_OF_PREDICATE.items():
        if predicate in ranks:
            evidence[code] = np.maximum(evidence[code], ranks[predicate])
    likelihood = np.ones((n, len(STATES)))
    for code in STEP_ORDER:
        likelihood[:, INDEX[code]] = (1 + SHARPNESS) * np.clip(evidence[code], 1e-3, 1) ** SHARPNESS
    g = INDEX[COMPRESSIONS]
    others = [INDEX[code] for code in STATES if code != COMPRESSIONS]
    likelihood[compressing, g] *= COMPRESSION_LIKELIHOOD_RATIO
    likelihood[np.ix_(np.flatnonzero(compressing), others)] /= COMPRESSION_LIKELIHOOD_RATIO
    likelihood[~compressing, g] /= 2
    p = np.ones(len(STATES)) / len(STATES)
    posterior = np.zeros((n, len(STATES)))
    for i in range(n):
        if i:
            p = p @ _TRANSITION
        p = p * likelihood[i]
        p /= p.sum()
        posterior[i] = p
    return posterior


def state_signal(posterior: np.ndarray, code: str) -> np.ndarray:
    """Robustness of "the rescuer is in step ``code``"."""
    return np.clip(2 * posterior[:, INDEX[code]] - 1, -1, 1)


def state_sequence(posterior: np.ndarray) -> list[str]:
    """Most probable state at every step."""
    return [STATES[i] for i in posterior.argmax(1)]
