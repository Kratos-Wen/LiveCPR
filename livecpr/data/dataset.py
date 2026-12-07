"""Recordings of the dataset and their annotation layers.

A :class:`Dataset` is opened on the directory that :func:`livecpr.data.download` creates. Each
:class:`Recording` reads its annotation files on first use.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Iterator, Optional

from livecpr.data.rubric import Rubric

SOURCES = ("hospital", "egoexo4d", "public")
BACKGROUND = "X"
COMPRESSIONS = "G"
SHOCK = "M"


@dataclass(frozen=True)
class Stream:
    """One camera of a recording.

    Attributes:
        stream_id: Identifier of the video.
        camera: ``cam1`` or ``cam2``.
        path: Location of the video file. For hospital recordings it is relative to the dataset
            directory; for Ego-Exo4D it is relative to the Ego-Exo4D release; public videos have none.
        width, height, fps, frames, duration: Properties of the annotated video.
    """

    stream_id: str
    camera: str
    path: Optional[str]
    width: int
    height: int
    fps: float
    frames: int
    duration: float


@dataclass(frozen=True)
class Event:
    """One annotated mistake event.

    Attributes:
        id: Event identifier.
        item: Rubric item, 1 to 30.
        origin: ``instructor``, ``expert``, ``score_sheet``, ``annotator`` or ``rule``.
        visible: Per camera, the earliest time in seconds at which the mistake can be recognized,
            or ``None`` if it cannot be seen from that camera.
        evidence: Per camera, ``visual``, ``audio`` or ``None``.
        fixed: Whether the rescuer fixed the mistake; ``None`` where not annotated.
        fix_time: Time at which the rescuer had fixed it.
        correction_time: Time at which an instructor or expert named the mistake.
        correction_text: What was said, where available.
    """

    id: str
    item: int
    origin: str
    visible: dict
    evidence: dict
    fixed: Optional[bool]
    fix_time: Optional[float]
    correction_time: Optional[float] = None
    correction_text: Optional[str] = None

    def observable_from(self, camera: str) -> bool:
        """Whether the mistake can be seen or heard from the given camera."""
        return self.visible.get(camera) is not None and self.evidence.get(camera) in ("visual", "audio")


@dataclass(frozen=True)
class Window:
    """A span in which a rubric item cannot be judged.

    Attributes:
        item: Rubric item.
        camera: Camera concerned, or ``None`` for every camera.
        start, end: Limits in seconds; ``None`` for the whole recording.
        reason: ``not_visible`` or ``no_ground_truth``.
    """

    item: int
    camera: Optional[str]
    start: Optional[float]
    end: Optional[float]
    reason: str

    def applies_to(self, camera: str) -> bool:
        return self.camera is None or self.camera == camera

    @property
    def limits(self) -> tuple[float, float]:
        """Start and end, with an unbounded window reaching to infinity on both sides."""
        return (
            float("-inf") if self.start is None else self.start,
            float("inf") if self.end is None else self.end,
        )


class Recording:
    """One recording with lazy access to its annotations.

    Attributes:
        sid: Recording identifier.
        source: ``hospital``, ``egoexo4d`` or ``public``.
        streams: Cameras of the recording by name.
        benchmark_camera: The camera that serves as the test stream.
        duration: Annotated duration in seconds.
        info: The full index entry (origin, site, session, attributes).
    """

    def __init__(self, entry: dict, root: Path, egoexo_root: Optional[Path] = None):
        self.info = entry
        self.sid: str = entry["sid"]
        self.source: str = entry["source"]
        self.benchmark_camera: str = entry["benchmark_camera"]
        self.duration: float = entry["duration_s"]
        self.streams = {
            s["camera"]: Stream(
                stream_id=s["stream_id"],
                camera=s["camera"],
                path=s.get("path") or s.get("origin_path"),
                width=s["video"]["width"],
                height=s["video"]["height"],
                fps=s["video"]["fps"],
                frames=s["video"]["frames"],
                duration=s["video"]["duration_s"],
            )
            for s in entry["streams"]
        }
        self._root = root
        self._egoexo_root = egoexo_root

    def __repr__(self) -> str:
        return f"Recording({self.sid!r}, source={self.source!r}, duration={self.duration:.1f}s)"

    def _read(self, layer: str) -> dict:
        with open(self._root / "annotations" / layer / f"{self.sid}.json", encoding="utf-8") as f:
            return json.load(f)

    @cached_property
    def events(self) -> list[Event]:
        """All annotated mistake events of the recording, in order of appearance."""
        out = []
        for e in self._read("events")["events"]:
            correction = e.get("correction") or {}
            out.append(
                Event(
                    id=e["id"],
                    item=e["item"],
                    origin=e["origin"],
                    visible=e["visible"],
                    evidence=e["evidence"],
                    fixed=e["fixed"],
                    fix_time=e["fix_time"],
                    correction_time=correction.get("time"),
                    correction_text=correction.get("text"),
                )
            )
        return out

    @cached_property
    def phases(self) -> list[tuple[float, float, str]]:
        """Action phases of the main rescuer as ``(start, end, code)``; a phase lasts until the next one."""
        onsets = [(p["start"], p["code"]) for p in self._read("phases")["phases"]]
        ends = [start for start, _ in onsets[1:]] + [self.duration]
        return [(start, end, code) for (start, code), end in zip(onsets, ends)]

    @cached_property
    def rescuer_tracks(self) -> dict[str, list[tuple[float, float, str]]]:
        """Phases per rescuer where several rescuers act; empty otherwise."""
        tracks = self._read("phases").get("rescuers") or {}
        return {k: [(p["start"], p["end"], p["code"]) for p in v] for k, v in tracks.items()}

    @cached_property
    def compressions(self) -> list[dict]:
        """Compression segments with the times of their strokes, occlusion spans and a ``verified`` flag."""
        return self._read("strokes")["compressions"]

    @cached_property
    def breaths(self) -> list[dict]:
        """Ventilation segments with the times of the individual breaths."""
        return self._read("strokes")["breaths"]

    @cached_property
    def score_sheet(self) -> dict[int, dict]:
        """Verdict (``correct``, ``wrong`` or ``not_judgeable``) and its source for each rubric item."""
        return {int(i): v for i, v in self._read("score_sheets")["items"].items()}

    @cached_property
    def not_judgeable(self) -> list[Window]:
        """Spans in which an item cannot be judged."""
        return [
            Window(w["item"], w["camera"], w["start"], w["end"], w["reason"])
            for w in self._read("score_sheets")["not_judgeable"]
        ]

    @cached_property
    def not_visible_marks(self) -> list[tuple[int, str, float]]:
        """Moments ``(item, camera, time)`` at which a mistake of an item was marked as not visible."""
        return [(m["item"], m["camera"], m["time"]) for m in self._read("score_sheets")["not_visible_marks"]]

    @cached_property
    def instructor_speech(self) -> list[dict]:
        """What the instructor said during a course session. Ground truth; never an input to a system."""
        return self._read("speech").get("instructor") or []

    @cached_property
    def rescuer_speech(self) -> list[tuple[float, float, str]]:
        """Utterances of the rescuer as ``(start, end, text)``: the speech a system may use as input.

        For Ego-Exo4D takes the text is read from the transcription released with Ego-Exo4D, which
        requires ``egoexo_root`` to be set on the dataset.
        """
        speech = self._read("speech")
        if speech["rescuer"] is not None:
            return [(u["start"], u["end"], u["text"]) for u in speech["rescuer"]]
        if self._egoexo_root is None:
            raise FileNotFoundError(
                f"{self.sid}: the rescuer speech of Ego-Exo4D takes is read from the Ego-Exo4D release; "
                "set egoexo_root to its directory"
            )
        with open(self._egoexo_root / speech["rescuer_source"]["path"], encoding="utf-8") as f:
            segments = json.load(f)["segments"]
        return [(s["start"], s["end"], s["text"].strip()) for s in segments if s["text"].strip()]

    @cached_property
    def device_speech(self) -> list[tuple[float, float, str]]:
        """Voice prompts of the training AED as ``(start, end, text)``; a system may use them as input.

        Available for hospital recordings; empty elsewhere. ``info`` of the speech file tells whether the
        list is exhaustive (see the dataset card).
        """
        return [(u["start"], u["end"], u["text"]) for u in self._read("speech").get("device") or []]

    def video_path(self, camera: Optional[str] = None) -> Optional[Path]:
        """Local path of a camera's video, or ``None`` if the video is not available locally.

        Hospital videos are looked up in the dataset directory and Ego-Exo4D videos in ``egoexo_root``.
        A public video has to be obtained from its source (``info['origin']``) and its segment
        saved as ``videos/public/<sid>.mp4`` in the dataset directory.
        """
        stream = self.streams[camera or self.benchmark_camera]
        if self.source == "public":
            path = self._root / "videos" / "public" / f"{self.sid}.mp4"
        elif stream.path is None:
            return None
        elif self.source == "hospital":
            path = self._root / stream.path
        elif self._egoexo_root is not None:
            path = self._egoexo_root / stream.path
        else:
            return None
        return path if path.exists() else None


class Dataset:
    """The LiveCPR recordings, or the recordings of one source.

    Args:
        root: Dataset directory holding ``annotations/`` (and ``videos/`` for hospital recordings).
        source: Restrict to ``hospital``, ``egoexo4d`` or ``public``; ``None`` or ``all`` for every source.
        egoexo_root: Directory of the Ego-Exo4D release, needed for the video and the rescuer speech
            of Ego-Exo4D takes.

    Example:
        >>> data = Dataset("LiveCPR", source="hospital")
        >>> for recording in data:
        ...     print(recording.sid, len(recording.events))
    """

    def __init__(self, root: str | Path, source: Optional[str] = None, egoexo_root: Optional[str | Path] = None):
        self.root = Path(root)
        if source in (None, "all"):
            source = None
        elif source not in SOURCES:
            raise ValueError(f"unknown source {source!r}; choose one of {SOURCES} or 'all'")
        index = self.root / "annotations" / "recordings.jsonl"
        if not index.exists():
            raise FileNotFoundError(f"{index} not found; download the dataset first (livecpr download)")
        self.rubric = Rubric(self.root / "annotations")
        egoexo = Path(egoexo_root) if egoexo_root else None
        self._recordings: dict[str, Recording] = {}
        with open(index, encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                if source is None or entry["source"] == source:
                    self._recordings[entry["sid"]] = Recording(entry, self.root, egoexo)

    def __len__(self) -> int:
        return len(self._recordings)

    def __iter__(self) -> Iterator[Recording]:
        return iter(self._recordings.values())

    def __getitem__(self, sid: str) -> Recording:
        return self._recordings[sid]

    def __contains__(self, sid: str) -> bool:
        return sid in self._recordings
