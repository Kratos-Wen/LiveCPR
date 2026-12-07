"""Running a model over a stream: one clip and two queries per decision step."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from livecpr.data.dataset import Recording
from livecpr.data.rubric import Rubric
from livecpr.evaluation.protocol import Prediction
from livecpr.models.queries import CORRECTION_QUERY, PREDICATE_QUERY

FRAME_RATE = 2.0
"""Frames per second shown to the model."""
CLIP_SECONDS = 4.0
STEP_SECONDS = 2.0
SPEECH_SECONDS = 12.0
MAX_PIXELS = 256 * 32 * 32
"""Frames with more pixels are scaled down to this number."""


@dataclass
class ModelOutput:
    """Answers of a model on one stream.

    Attributes:
        times: Decision steps in seconds, shape ``(n,)``. A step at time ``t`` has seen the stream
            up to ``t``.
        corrections: Scores of the correction query, ``(n, 20)``, columns as in ``CORRECTION_QUERY.names``.
        predicates: Scores of the predicate query, ``(n, 25)``, columns as in ``PREDICATE_QUERY.names``;
            ``None`` if the query was not run.
    """

    times: np.ndarray
    corrections: np.ndarray
    predicates: Optional[np.ndarray] = None

    def prediction(self) -> Prediction:
        """The model alone as a system: the score of a corrective action is that of its option, with threshold 0."""
        return Prediction(self.times, {name: self.corrections[:, i] for i, name in enumerate(CORRECTION_QUERY.names)})

    def probabilities(self, rubric: Rubric) -> tuple[dict, dict]:
        """The answers as the monitor reads them.

        Returns:
            The probability of every step predicate, and for every rubric item the probability of
            the corrective action it belongs to.
        """
        if self.predicates is None:
            raise ValueError("the monitor needs the predicate query")
        probability = lambda x: np.round((1 / (1 + np.exp(-x))).astype(float), 5)
        predicates = {name: probability(self.predicates[:, i]) for i, name in enumerate(PREDICATE_QUERY.names)}
        column = {name: i for i, name in enumerate(CORRECTION_QUERY.names)}
        judgements = {item: probability(self.corrections[:, column[rubric.action_of[item]]]) for item in rubric.items}
        return predicates, judgements

    def save(self, path: str | Path) -> None:
        """Write the output as an ``.npz`` file."""
        arrays = {"times": self.times, "corrections": self.corrections}
        if self.predicates is not None:
            arrays["predicates"] = self.predicates
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "ModelOutput":
        """Read an output written by :meth:`save`."""
        with np.load(path) as z:
            return cls(z["times"], z["corrections"], z["predicates"] if "predicates" in z else None)


def _fit(image: np.ndarray) -> np.ndarray:
    from PIL import Image

    h, w = image.shape[:2]
    scale = min(1.0, math.sqrt(MAX_PIXELS / (w * h)))
    size = (max(32, round(w * scale / 2) * 2), max(32, round(h * scale / 2) * 2))
    return np.asarray(Image.fromarray(image).resize(size, Image.BICUBIC))


def read_frames(path: str | Path) -> list[np.ndarray]:
    """Decode a video at two frames per second, scaled down to at most ``MAX_PIXELS`` pixels."""
    import av

    frames = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            if frame.time is None or frame.time + 1e-6 < len(frames) / FRAME_RATE:
                continue
            frames.append(_fit(frame.to_ndarray(format="rgb24")))
    return frames


def recent_speech(speech: list, t: float) -> str:
    """What the rescuer said in the twelve seconds before ``t``, as one line of text."""
    heard = [text for start, end, text in speech if end > t - SPEECH_SECONDS and start <= t and text.strip()]
    return " / ".join(heard) or "(nothing)"


def run(model, recording: Recording, camera: Optional[str] = None, predicates: bool = True) -> ModelOutput:
    """Run a model over one stream of a recording.

    Every two seconds the model sees the last four seconds of video and the rescuer's speech of the
    last twelve seconds as text, and answers the correction query and the predicate query. Nothing
    after the decision step is shown to it.

    Args:
        model: An object with the ``score`` method of :class:`livecpr.models.base.Model`.
        recording: The recording.
        camera: Camera to use; the benchmark camera by default.
        predicates: Also run the predicate query, which the monitor needs.

    Raises:
        FileNotFoundError: If the video of the camera is not available locally.
    """
    path = recording.video_path(camera)
    if path is None:
        raise FileNotFoundError(f"{recording.sid}: no local video for camera {camera or recording.benchmark_camera}")
    frames = read_frames(path)
    speech = recording.rescuer_speech
    times, corrections, steps = [], [], []
    t = CLIP_SECONDS
    while t <= len(frames) / FRAME_RATE + 1e-6:
        clip = list(frames[int(round((t - CLIP_SECONDS) * FRAME_RATE)): int(round(t * FRAME_RATE))])
        if len(clip) % 2:
            clip.append(clip[-1])  # video encoders merge frames in pairs
        clip, said = np.stack(clip), recent_speech(speech, t)
        corrections.append(model.score(clip, said, CORRECTION_QUERY))
        if predicates:
            steps.append(model.score(clip, said, PREDICATE_QUERY))
        times.append(t)
        t += STEP_SECONDS
    return ModelOutput(np.array(times), np.array(corrections, np.float32).reshape(len(times), len(CORRECTION_QUERY.names)),
                       np.array(steps, np.float32).reshape(len(times), len(PREDICATE_QUERY.names)) if predicates else None)
