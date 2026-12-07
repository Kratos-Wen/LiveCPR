"""Evaluate your own model on LiveCPR, alone and with MONITOR.

A model takes part by answering multiple-choice questions about a four-second clip; see
``livecpr.models.Model``. The model below answers at random and stands in for yours.

Usage: python examples/evaluate_custom_model.py <dataset directory> <working directory>
"""

import sys

import numpy as np

from livecpr.data import Dataset
from livecpr.evaluation import Benchmark
from livecpr.pipeline import model_predictions, monitor_predictions, query_model


class RandomModel:
    """Scores every option at random."""

    def __init__(self, seed: int = 0):
        self._rng = np.random.default_rng(seed)

    def score(self, clip, speech, query):
        return self._rng.normal(size=len(query.names)).astype(np.float32)


def main(data_root: str, work: str) -> None:
    data = Dataset(data_root, source="hospital")
    skipped = query_model(data, RandomModel(), f"{work}/answers")
    if skipped:
        sys.exit(f"{len(skipped)} recordings have no local video; download the videos first (livecpr download)")
    benchmark = Benchmark(data)
    for name, predictions in (("model alone", model_predictions(data, f"{work}/answers")),
                              ("with MONITOR", monitor_predictions(data, f"{work}/answers"))):
        result = benchmark.evaluate(predictions, threshold=0.0, latency=0.0)
        print(f"{name:14s} recall on critical mistakes {100 * result['recall_critical']:5.1f} %, "
              f"precision {100 * result['precision']:5.1f} %, {result['reminders_per_minute']:.1f} reminders per minute")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
