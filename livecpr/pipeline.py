"""From videos to predictions: querying a model, measuring, and running the monitor."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from livecpr.data.dataset import Dataset, Recording
from livecpr.evaluation.protocol import Prediction
from livecpr.models.runner import ModelOutput, run
from livecpr.monitor import Evidence, Monitor


def query_model(dataset: Dataset, model, directory: str | Path, predicates: bool = True) -> list[str]:
    """Run a model over the benchmark stream of every recording whose video is available locally.

    One file ``<sid>.npz`` is written per recording; recordings that have one are skipped, so an
    interrupted run can be continued.

    Returns:
        The recordings that were skipped because their video is not available.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    unavailable = []
    for recording in dataset:
        target = directory / f"{recording.sid}.npz"
        if target.exists():
            continue
        if recording.video_path() is None:
            unavailable.append(recording.sid)
            continue
        run(model, recording, predicates=predicates).save(target)
    return unavailable


def measure(dataset: Dataset, directory: str | Path, pose=None, detector=None) -> None:
    """Measure the motion of the rescuer's upper body and the rescuer's visibility on every local video.

    Args:
        dataset: The recordings.
        directory: Where one ``<sid>.npz`` per recording is written; existing files are kept.
        pose: A :class:`livecpr.perception.PoseEstimator`, or ``None`` to leave the motion out.
        detector: A :class:`livecpr.perception.BodyPartDetector`, or ``None`` to leave the visibility out.
    """
    from livecpr.perception import body_motion, rescuer_visibility

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for recording in dataset:
        target, video = directory / f"{recording.sid}.npz", recording.video_path()
        if target.exists() or video is None:
            continue
        arrays = {}
        if pose is not None:
            arrays["motion_t"], arrays["motion_v"], arrays["frame_rate"] = body_motion(video, pose)
        if detector is not None:
            arrays["visible_t"], arrays["visible"] = rescuer_visibility(video, detector)
        np.savez_compressed(target, **arrays)


def evidence(recording: Recording, output: ModelOutput, measurements: Optional[str | Path], rubric) -> Evidence:
    """Assemble the evidence of one stream from a model's answers, the measurements and the rescuer's speech."""
    predicates, judgements = output.probabilities(rubric)
    motion = visibility = frame_rate = None
    if measurements is not None and Path(measurements).exists():
        with np.load(measurements) as z:
            if "motion_t" in z:
                motion = (z["motion_t"].astype(float), z["motion_v"].astype(float))
                frame_rate = float(z["frame_rate"]) if "frame_rate" in z else None
            if "visible_t" in z:
                visibility = (z["visible_t"].astype(float), z["visible"])
    speech = [(end, text) for _, end, text in recording.rescuer_speech]
    return Evidence(recording.sid, output.times, predicates, judgements, motion, visibility, speech, frame_rate)


def model_predictions(dataset: Dataset, outputs: str | Path) -> dict[str, Prediction]:
    """Predictions of the model alone, for the recordings that have an output file."""
    outputs = Path(outputs)
    return {r.sid: ModelOutput.load(outputs / f"{r.sid}.npz").prediction()
            for r in dataset if (outputs / f"{r.sid}.npz").exists()}


def monitor_predictions(dataset: Dataset, outputs: str | Path, measurements: Optional[str | Path] = None) -> dict[str, Prediction]:
    """Predictions of the monitor on top of a model, for the recordings that have an output file.

    Each collection (a hospital site, Ego-Exo4D, the public videos) is treated as one deployment:
    its streams are processed in the order of their identifiers by a monitor of their own, so the
    result does not depend on the order of the dataset.
    """
    outputs = Path(outputs)
    predictions = {}
    collection = lambda r: (r.source, r.info.get("site") or "")
    for group in sorted({collection(r) for r in dataset}):
        monitor = Monitor(dataset.rubric)
        for recording in sorted((r for r in dataset if collection(r) == group), key=lambda r: r.sid):
            path = outputs / f"{recording.sid}.npz"
            if not path.exists():
                continue
            measured = Path(measurements) / f"{recording.sid}.npz" if measurements else None
            predictions[recording.sid] = monitor.verify(evidence(recording, ModelOutput.load(path), measured, dataset.rubric))
    return predictions
