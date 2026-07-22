"""Frame-aligned landmark artifact: in-memory model + on-disk serialization."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

NUM_HANDS = 2
NUM_LANDMARKS = 21
HAND_LABELS: tuple[str, ...] = ("Left", "Right")

# Standard MediaPipe 21-point hand skeleton connections (wrist=0 ... tips).
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (5, 9), (9, 10), (10, 11), (11, 12),   # middle
    (9, 13), (13, 14), (14, 15), (15, 16), # ring
    (13, 17), (17, 18), (18, 19), (19, 20),# pinky
    (0, 17),                               # palm base
)

LANDMARKS_FILENAME = "landmarks.npz"
METADATA_FILENAME = "metadata.json"


@dataclass
class LandmarkArtifact:
    """Per-frame hand landmark data, aligned 1:1 with source video frames.

    Missing detections are represented with ``NaN`` (float arrays), ``False``
    (``detected``) and ``""`` (``handedness``). Hand slot 0 is Left and slot 1
    is Right, so array index ``i`` always refers to source frame ``i``.
    """

    timestamps_ms: np.ndarray            # (T,) int64
    detected: np.ndarray                 # (T, 2) bool
    image_landmarks: np.ndarray          # (T, 2, 21, 3) float32, normalized x,y,z
    world_landmarks: np.ndarray          # (T, 2, 21, 3) float32, meters
    handedness: np.ndarray               # (T, 2) unicode: "Left"/"Right"/""
    handedness_score: np.ndarray         # (T, 2) float32
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.timestamps_ms = np.asarray(self.timestamps_ms, dtype=np.int64)
        self.detected = np.asarray(self.detected, dtype=bool)
        self.image_landmarks = np.asarray(self.image_landmarks, dtype=np.float32)
        self.world_landmarks = np.asarray(self.world_landmarks, dtype=np.float32)
        self.handedness = np.asarray(self.handedness).astype(str)
        self.handedness_score = np.asarray(self.handedness_score, dtype=np.float32)
        self._validate()

    def _validate(self) -> None:
        t = self.num_frames
        expected = {
            "timestamps_ms": (t,),
            "detected": (t, NUM_HANDS),
            "image_landmarks": (t, NUM_HANDS, NUM_LANDMARKS, 3),
            "world_landmarks": (t, NUM_HANDS, NUM_LANDMARKS, 3),
            "handedness": (t, NUM_HANDS),
            "handedness_score": (t, NUM_HANDS),
        }
        for name, shape in expected.items():
            actual = getattr(self, name).shape
            if actual != shape:
                raise ValueError(
                    f"LandmarkArtifact.{name} has shape {actual}, expected {shape}."
                )

    @property
    def num_frames(self) -> int:
        return int(self.timestamps_ms.shape[0])

    @property
    def num_detected(self) -> int:
        """Number of frames containing at least one detected hand."""
        return int(np.count_nonzero(np.any(self.detected, axis=1)))

    def save(self, directory: str | Path) -> tuple[Path, Path]:
        """Write ``landmarks.npz`` and ``metadata.json`` into ``directory``."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        npz_path = directory / LANDMARKS_FILENAME
        json_path = directory / METADATA_FILENAME

        np.savez_compressed(
            npz_path,
            timestamps_ms=self.timestamps_ms,
            detected=self.detected,
            image_landmarks=self.image_landmarks,
            world_landmarks=self.world_landmarks,
            handedness=self.handedness,
            handedness_score=self.handedness_score,
        )

        meta = dict(self.metadata)
        meta.update(
            num_frames=self.num_frames,
            num_detected=self.num_detected,
            detection_rate=(
                self.num_detected / self.num_frames if self.num_frames else 0.0
            ),
            num_hands=NUM_HANDS,
            hand_slots=list(HAND_LABELS),
            num_landmarks=NUM_LANDMARKS,
            hand_connections=[list(c) for c in HAND_CONNECTIONS],
        )
        json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return npz_path, json_path

    @classmethod
    def load(cls, path: str | Path) -> LandmarkArtifact:
        """Load an artifact from a directory or a ``landmarks.npz`` file."""
        path = Path(path)
        if path.is_dir():
            npz_path = path / LANDMARKS_FILENAME
            json_path = path / METADATA_FILENAME
        else:
            npz_path = path
            json_path = path.with_name(METADATA_FILENAME)

        with np.load(npz_path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}

        metadata: dict = {}
        if json_path.is_file():
            metadata = json.loads(json_path.read_text(encoding="utf-8"))

        return cls(
            timestamps_ms=arrays["timestamps_ms"],
            detected=arrays["detected"],
            image_landmarks=arrays["image_landmarks"],
            world_landmarks=arrays["world_landmarks"],
            handedness=arrays["handedness"],
            handedness_score=arrays["handedness_score"],
            metadata=metadata,
        )


def empty_frame_arrays(num_frames: int) -> dict[str, np.ndarray]:
    """Return two-hand NaN/False-initialized arrays for ``num_frames`` frames."""
    nan_landmarks = np.full(
        (num_frames, NUM_HANDS, NUM_LANDMARKS, 3), np.nan, dtype=np.float32
    )
    return {
        "timestamps_ms": np.zeros(num_frames, dtype=np.int64),
        "detected": np.zeros((num_frames, NUM_HANDS), dtype=bool),
        "image_landmarks": nan_landmarks.copy(),
        "world_landmarks": nan_landmarks.copy(),
        "handedness": np.full((num_frames, NUM_HANDS), "", dtype="<U5"),
        "handedness_score": np.full(
            (num_frames, NUM_HANDS), np.nan, dtype=np.float32
        ),
    }
