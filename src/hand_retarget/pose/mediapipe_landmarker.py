"""Run MediaPipe Hand Landmarker over decoded video frames (VIDEO mode, 2 hands)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import mediapipe as mp
import numpy as np

from hand_retarget.pose.artifact import (
    HAND_LABELS,
    NUM_HANDS,
    NUM_LANDMARKS,
    LandmarkArtifact,
    empty_frame_arrays,
)
from hand_retarget.pose.model import resolve_model_path

_BaseOptions = mp.tasks.BaseOptions
_HandLandmarker = mp.tasks.vision.HandLandmarker
_HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
_RunningMode = mp.tasks.vision.RunningMode


def _make_landmarker(
    model_path: Path,
    *,
    min_detection_confidence: float,
    min_presence_confidence: float,
    min_tracking_confidence: float,
):
    options = _HandLandmarkerOptions(
        base_options=_BaseOptions(model_asset_path=str(model_path)),
        running_mode=_RunningMode.VIDEO,
        num_hands=NUM_HANDS,
        min_hand_detection_confidence=min_detection_confidence,
        min_hand_presence_confidence=min_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    return _HandLandmarker.create_from_options(options)


def run_landmarker(
    frames_rgb: Iterable[np.ndarray],
    timestamps_ms: list[int],
    *,
    model_path: str | Path | None = None,
    min_detection_confidence: float = 0.5,
    min_presence_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    metadata: dict | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> LandmarkArtifact:
    """Detect up to two hands per frame and return a frame-aligned artifact.

    ``frames_rgb`` yields contiguous RGB uint8 frames; ``timestamps_ms`` is a
    parallel list of strictly increasing millisecond timestamps (one per frame).
    Frames without a detection keep NaN/False placeholders so the output stays
    aligned 1:1 with the source video.
    """
    num_frames = len(timestamps_ms)
    arrays = empty_frame_arrays(num_frames)
    arrays["timestamps_ms"] = np.asarray(timestamps_ms, dtype=np.int64)

    resolved = Path(model_path) if model_path is not None else resolve_model_path()

    landmarker = _make_landmarker(
        resolved,
        min_detection_confidence=min_detection_confidence,
        min_presence_confidence=min_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    try:
        prev_ts = None
        for i, frame in enumerate(frames_rgb):
            if i >= num_frames:
                break
            ts = int(timestamps_ms[i])
            # detect_for_video requires strictly increasing timestamps.
            if prev_ts is not None and ts <= prev_ts:
                ts = prev_ts + 1
            prev_ts = ts

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            result = landmarker.detect_for_video(mp_image, ts)
            _store_result(arrays, i, result)

            if progress is not None:
                progress(i + 1, num_frames)
    finally:
        landmarker.close()

    meta = dict(metadata or {})
    meta.setdefault("model_path", str(resolved))
    meta["num_hands"] = NUM_HANDS
    meta["hand_slots"] = list(HAND_LABELS)
    meta.setdefault("running_mode", "VIDEO")

    return LandmarkArtifact(metadata=meta, **arrays)


def _store_result(arrays: dict[str, np.ndarray], index: int, result) -> None:
    """Write a frame's detections into stable Left/Right hand slots."""
    hand_landmarks = getattr(result, "hand_landmarks", None)
    if not hand_landmarks:
        return  # leave NaN/False placeholders

    world = getattr(result, "hand_world_landmarks", None)
    handedness = getattr(result, "handedness", None)

    detections = []
    for result_index, image_lms in enumerate(hand_landmarks[:NUM_HANDS]):
        top = None
        if handedness and result_index < len(handedness) and handedness[result_index]:
            top = handedness[result_index][0]
        label = ""
        if top is not None:
            label = getattr(top, "category_name", "") or getattr(top, "display_name", "")
        detections.append((str(label), result_index, image_lms, top))

    # Reserve recognized handedness slots first; unknown/duplicate labels use a
    # remaining slot without displacing a stable Left/Right assignment.
    detections.sort(key=lambda detection: detection[0] not in HAND_LABELS)
    used_slots: set[int] = set()
    for label, result_index, image_lms, top in detections:
        if len(image_lms) != NUM_LANDMARKS:
            continue

        preferred_slot = HAND_LABELS.index(label) if label in HAND_LABELS else None
        if preferred_slot is not None and preferred_slot not in used_slots:
            slot = preferred_slot
        else:
            free_slots = (slot for slot in range(NUM_HANDS) if slot not in used_slots)
            slot = next(free_slots, None)
            if slot is None:
                break

        used_slots.add(slot)
        arrays["detected"][index, slot] = True
        arrays["image_landmarks"][index, slot] = np.array(
            [[lm.x, lm.y, lm.z] for lm in image_lms], dtype=np.float32
        )

        if world and result_index < len(world) and len(world[result_index]) == NUM_LANDMARKS:
            arrays["world_landmarks"][index, slot] = np.array(
                [[lm.x, lm.y, lm.z] for lm in world[result_index]], dtype=np.float32
            )

        arrays["handedness"][index, slot] = HAND_LABELS[slot]
        if top is not None:
            arrays["handedness_score"][index, slot] = np.float32(
                getattr(top, "score", np.nan)
            )
