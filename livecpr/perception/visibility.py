"""Whether the rescuer is in view, which the monitor counts as ignorance when they are not."""

from __future__ import annotations

from pathlib import Path

import numpy as np

RESCUER_PARTS = frozenset({0, 28, 29, 30, 31, 32, 33})
"""Classes of the detector that show a rescuer at work: the body, an elbow, the wrists and the hands."""
MIN_SCORE = 0.2
SAMPLE_SECONDS = 0.2
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
_STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


class BodyPartDetector:
    """A DEIMv2 detector of 49 whole-body classes, exported to ONNX with boxes only.

    Args:
        path: The ONNX file (``deimv2_dinov3_s_wholebody49``).
        device: ``"cuda"`` or ``"cpu"``.
    """

    def __init__(self, path: str | Path, device: str = "cuda"):
        import onnxruntime

        providers = (["CUDAExecutionProvider"] if device == "cuda" else []) + ["CPUExecutionProvider"]
        self._session = onnxruntime.InferenceSession(str(path), providers=providers)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Class indices of the detections in a BGR image whose score reaches ``MIN_SCORE``."""
        import cv2

        x = cv2.cvtColor(cv2.resize(image, (640, 640)), cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        detections = self._session.run(None, {"images": ((x - _MEAN) / _STD)[None]})[0][0]
        return detections[detections[:, 5] >= MIN_SCORE, 0].astype(int)


def rescuer_visibility(video: str | Path, detector: BodyPartDetector) -> tuple[np.ndarray, np.ndarray]:
    """Whether a rescuer is detected, five times per second.

    Returns:
        ``(t, visible)``: the times of the sampled frames and a boolean per frame.
    """
    import av

    times, visible = [], []
    last = -1.0
    with av.open(str(video)) as container:
        for frame in container.decode(container.streams.video[0]):
            if frame.time is None or frame.time - last < SAMPLE_SECONDS - 1e-3:
                continue
            last = frame.time
            times.append(frame.time)
            visible.append(bool(RESCUER_PARTS & set(detector(frame.to_ndarray(format="bgr24")).tolist())))
    return np.array(times, np.float32), np.array(visible, bool)
