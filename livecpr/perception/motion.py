"""Vertical motion of the rescuer's upper body, from which the monitor reads the compression strokes.

The rescuer is followed with a 2D pose estimator. The region around the shoulders, elbows and
wrists is cut from every frame, and the median vertical optical flow inside it is the velocity
signal. Everything is computed from the current and earlier frames only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

UPPER_BODY = [5, 6, 7, 8, 9, 10]
"""COCO indices of the shoulders, elbows and wrists."""
WRISTS = [9, 10]
MIN_CONFIDENCE = 0.3
CROP_WIDTH = 96


class PoseEstimator:
    """Whole-body 2D pose of up to two people per frame, with RTMPose from the ``rtmlib`` package.

    Args:
        device: ``"cuda"`` or ``"cpu"``.
        mode: Model size of ``rtmlib.Wholebody``.
    """

    def __init__(self, device: str = "cuda", mode: str = "balanced"):
        from rtmlib import Wholebody

        self._model = Wholebody(mode=mode, backend="onnxruntime", device=device)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Keypoints of the two largest people in a BGR image, ``(2, 133, 3)`` as x, y and confidence."""
        points, confidence = self._model(image)
        out = np.zeros((2, 133, 3), np.float32)
        if len(points):
            area = [np.ptp(p[:, 0]) * np.ptp(p[:, 1]) for p in points]
            for slot, person in enumerate(np.argsort(area)[::-1][:2]):
                out[slot, :, :2] = points[person]
                out[slot, :, 2] = confidence[person]
        return out


class _RescuerTracker:
    """Follows the rescuer: the largest person with visible wrists at first, then the one whose wrists are nearest to the last position."""

    def __init__(self):
        self._wrists = None

    def __call__(self, people: np.ndarray) -> np.ndarray:
        candidates = []
        for person in people:
            wrists = person[WRISTS]
            if wrists[:, 2].mean() < MIN_CONFIDENCE:
                continue
            body = person[:17, :2]
            candidates.append((person, wrists[:, :2].mean(0), np.ptp(body[:, 0]) * np.ptp(body[:, 1])))
        if not candidates:
            lost = people[0].copy()
            lost[:, 2] = 0
            return lost
        if self._wrists is None:
            person, centre, _ = max(candidates, key=lambda c: c[2])
        else:
            person, centre, _ = min(candidates, key=lambda c: np.linalg.norm(c[1] - self._wrists))
        self._wrists = centre
        return person


def _upper_body_box(recent: np.ndarray):
    """Box around the upper-body keypoints of the last two seconds, enlarged by 40 %; ``None`` if too few are visible."""
    points = recent[:, UPPER_BODY]
    visible = points[:, :, 2] > MIN_CONFIDENCE
    if visible.sum() < 6:
        return None
    xs, ys = points[:, :, 0][visible], points[:, :, 1][visible]
    x0, x1 = np.percentile(xs, 5), np.percentile(xs, 95)
    y0, y1 = np.percentile(ys, 5), np.percentile(ys, 95)
    w, h = x1 - x0, y1 - y0
    return np.array([x0 - 0.2 * w, y0 - 0.2 * h, x1 + 0.2 * w, y1 + 0.2 * h])


def body_motion(video: str | Path, pose: PoseEstimator) -> tuple[np.ndarray, np.ndarray, float]:
    """Vertical velocity of the rescuer's upper body per frame.

    Args:
        video: Path of the video.
        pose: The pose estimator.

    Returns:
        ``(t, v, frame_rate)``: frame times in seconds, the median vertical Farneback flow inside
        the upper-body region in pixels of the 96-pixel-wide crop per frame, and the frame rate of
        the video. Frames in which the rescuer is not found are left out.
    """
    import av
    import cv2

    times, velocity = [], []
    tracker, history = _RescuerTracker(), []
    anchor = previous = None
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        frame_rate = float(stream.average_rate)
        fps = int(round(frame_rate))
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            image = frame.to_ndarray(format="bgr24")
            history.append(tracker(pose(image)))
            del history[: -(2 * fps + 1)]
            box = _upper_body_box(np.stack(history))
            if box is None:
                previous = None
                continue
            if anchor is None or np.abs(box - anchor).max() > 0.15 * (anchor[2] - anchor[0] + 1):
                anchor, previous = box, None  # the rescuer has moved: cut a new region
            height, width = image.shape[:2]
            x0, y0 = int(round(max(0, anchor[0]))), int(round(max(0, anchor[1])))
            x1, y1 = int(round(min(width, anchor[2]))), int(round(min(height, anchor[3])))
            if x1 - x0 < 10 or y1 - y0 < 10:
                previous = None
                continue
            gray = frame.to_ndarray(format="gray")[y0:y1, x0:x1]
            crop = cv2.resize(gray, (CROP_WIDTH, max(16, int(CROP_WIDTH * (y1 - y0) / (x1 - x0)))))
            if previous is not None and previous.shape == crop.shape:
                flow = cv2.calcOpticalFlowFarneback(previous, crop, None, 0.5, 2, 9, 2, 5, 1.1, 0)
                times.append(frame.time)
                velocity.append(float(np.median(flow[..., 1])))
            previous = crop
    return np.array(times, np.float32), np.array(velocity, np.float32), frame_rate
