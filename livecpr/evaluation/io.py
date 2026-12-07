"""Reading and writing a system's predictions.

Predictions are stored one file per recording, ``<sid>.npz``, with three arrays:

``times``
    time steps in seconds, shape ``(n,)``
``names``
    what each column scores: corrective actions (``"depth"``, ``"interruption"``, ...) or rubric
    items (``"14"``, ``"17"``, ...), shape ``(k,)``
``scores``
    one score per time step and column, shape ``(n, k)``; ``nan`` where the system gave none
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np

from livecpr.evaluation.protocol import Prediction


def save_predictions(directory: str | Path, predictions: Mapping[str, Prediction]) -> None:
    """Write one ``<sid>.npz`` per recording."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for sid, prediction in predictions.items():
        names = list(prediction.scores)
        scores = np.stack([prediction.scores[n] for n in names], axis=1) if names else np.zeros((len(prediction.times), 0))
        np.savez_compressed(directory / f"{sid}.npz", times=prediction.times,
                            names=np.array([str(n) for n in names]), scores=scores)


def load_predictions(directory: str | Path) -> dict[str, Prediction]:
    """Read every ``<sid>.npz`` of a directory. Columns named by digits are read as rubric items."""
    out = {}
    for path in sorted(Path(directory).glob("*.npz")):
        with np.load(path) as z:
            names = [str(n) for n in z["names"]]
            per_item = bool(names) and all(n.isdigit() for n in names)
            keys = [int(n) for n in names] if per_item else names
            out[path.stem] = Prediction(z["times"], {k: z["scores"][:, i] for i, k in enumerate(keys)})
    if not out:
        raise FileNotFoundError(f"no .npz predictions found in {directory}")
    return out
