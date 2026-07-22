"""Tests for landmark overlay drawing."""

from __future__ import annotations

import numpy as np
from tests.helpers import make_artifact

import hand_retarget.visualization.hand_overlay as overlay_mod
from hand_retarget.visualization.hand_overlay import annotate_frame, draw_hand


def _blank(width: int = 64, height: int = 48) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_draw_hand_marks_pixels():
    frame = _blank()
    artifact = make_artifact(num_frames=1, detected_every=1)
    out = draw_hand(frame, artifact.image_landmarks[0, 1])
    # Something was drawn (non-zero pixels present).
    assert out.shape == frame.shape
    assert np.count_nonzero(out) > 0


def test_annotate_detected_frame_draws_landmarks():
    artifact = make_artifact(num_frames=2, detected_every=1)
    frame = _blank()
    annotated = annotate_frame(frame, artifact, 0)
    # Original frame is not mutated (annotate returns a copy).
    assert np.count_nonzero(frame) == 0
    assert np.count_nonzero(annotated) > 0


def test_annotate_draws_both_detected_hands(monkeypatch):
    artifact = make_artifact(
        num_frames=1, detected_every=1, hands=("Left", "Right")
    )
    drawn: list[np.ndarray] = []

    def fake_draw(frame, landmarks, **kwargs):
        drawn.append(landmarks)
        return frame

    monkeypatch.setattr(overlay_mod, "draw_hand", fake_draw)
    annotate_frame(_blank(), artifact, 0)

    assert len(drawn) == 2
    np.testing.assert_array_equal(drawn[0], artifact.image_landmarks[0, 0])
    np.testing.assert_array_equal(drawn[1], artifact.image_landmarks[0, 1])


def test_annotate_missing_frame_shows_message():
    artifact = make_artifact(num_frames=2, detected_every=2)  # frame 1 missing
    frame = _blank()
    annotated = annotate_frame(frame, artifact, 1)
    # The "No hand detected" label draws some pixels but no green skeleton dots.
    assert np.count_nonzero(annotated) > 0


def test_draw_hand_skips_nan_points():
    frame = _blank()
    lms = np.full((21, 3), np.nan, dtype=np.float32)
    out = draw_hand(frame, lms)
    # All-NaN landmarks means nothing is drawn.
    assert np.count_nonzero(out) == 0
