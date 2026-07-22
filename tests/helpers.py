"""Shared test helpers: synthetic artifacts and videos."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from hand_retarget.pose.artifact import (
    HAND_LABELS,
    NUM_LANDMARKS,
    LandmarkArtifact,
    empty_frame_arrays,
)


def make_artifact(
    num_frames: int = 5,
    *,
    detected_every: int = 1,
    hands: tuple[str, ...] = ("Right",),
) -> LandmarkArtifact:
    """Build a small artifact where some frames have detections and some don't."""
    arrays = empty_frame_arrays(num_frames)
    for i in range(num_frames):
        arrays["timestamps_ms"][i] = i * 33
        if detected_every and i % detected_every == 0:
            for hand in hands:
                slot = HAND_LABELS.index(hand)
                arrays["detected"][i, slot] = True
                # A simple finite landmark grid; offset hands so both are visible.
                center = 0.35 if hand == "Left" else 0.65
                xs = np.linspace(center - 0.15, center + 0.15, NUM_LANDMARKS, dtype=np.float32)
                ys = np.full(NUM_LANDMARKS, 0.5, dtype=np.float32)
                zs = np.zeros(NUM_LANDMARKS, dtype=np.float32)
                image_landmarks = np.stack([xs, ys, zs], axis=1)
                arrays["image_landmarks"][i, slot] = image_landmarks
                arrays["world_landmarks"][i, slot] = np.stack(
                    [xs - center, ys - 0.5, zs], axis=1
                )
                arrays["handedness"][i, slot] = hand
                arrays["handedness_score"][i, slot] = np.float32(0.95)
    return LandmarkArtifact(metadata={"source_filename": "synthetic"}, **arrays)


def write_test_video(
    path: Path,
    *,
    num_frames: int = 6,
    width: int = 64,
    height: int = 48,
    fps: float = 30.0,
) -> Path:
    """Write a tiny solid-color mp4 using OpenCV. Returns the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), "OpenCV could not open a VideoWriter for the test clip"
    for i in range(num_frames):
        frame = np.full((height, width, 3), (i * 10) % 256, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path
