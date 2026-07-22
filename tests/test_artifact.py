"""Tests for LandmarkArtifact serialization and validation."""

from __future__ import annotations

import numpy as np
import pytest
from tests.helpers import make_artifact

from hand_retarget.pose.artifact import (
    HAND_CONNECTIONS,
    HAND_LABELS,
    NUM_HANDS,
    NUM_LANDMARKS,
    LandmarkArtifact,
    empty_frame_arrays,
)


def test_round_trip_preserves_arrays(tmp_path):
    artifact = make_artifact(
        num_frames=7, detected_every=2, hands=("Left", "Right")
    )
    artifact.save(tmp_path)

    loaded = LandmarkArtifact.load(tmp_path)

    assert loaded.num_frames == 7
    np.testing.assert_array_equal(loaded.detected, artifact.detected)
    np.testing.assert_array_equal(loaded.timestamps_ms, artifact.timestamps_ms)
    np.testing.assert_allclose(loaded.image_landmarks, artifact.image_landmarks, equal_nan=True)
    np.testing.assert_allclose(loaded.world_landmarks, artifact.world_landmarks, equal_nan=True)
    np.testing.assert_array_equal(loaded.handedness, artifact.handedness)


def test_missing_frames_are_nan_and_aligned():
    artifact = make_artifact(num_frames=4, detected_every=2)
    # frames 1 and 3 have no detection
    assert not np.any(artifact.detected[1])
    assert np.isnan(artifact.image_landmarks[1]).all()
    assert np.isnan(artifact.handedness_score[1]).all()
    assert np.all(artifact.handedness[1] == "")
    # detection count is exact
    assert artifact.num_detected == 2


def test_load_from_npz_file_directly(tmp_path):
    artifact = make_artifact(num_frames=3)
    npz_path, _ = artifact.save(tmp_path)
    loaded = LandmarkArtifact.load(npz_path)
    assert loaded.num_frames == 3


def test_metadata_written_with_derived_fields(tmp_path):
    import json

    artifact = make_artifact(num_frames=5, detected_every=2)
    _, json_path = artifact.save(tmp_path)
    meta = json.loads(json_path.read_text())
    assert meta["num_frames"] == 5
    assert meta["num_detected"] == 3
    assert meta["num_hands"] == NUM_HANDS
    assert meta["hand_slots"] == list(HAND_LABELS)
    assert meta["num_landmarks"] == NUM_LANDMARKS
    assert meta["hand_connections"] == [list(c) for c in HAND_CONNECTIONS]


def test_shape_validation_rejects_bad_arrays():
    arrays = empty_frame_arrays(3)
    arrays["image_landmarks"] = np.zeros(
        (3, NUM_HANDS, NUM_LANDMARKS, 2), dtype=np.float32
    )
    with pytest.raises(ValueError, match="image_landmarks"):
        LandmarkArtifact(**arrays)


def test_two_hand_shapes_and_frame_level_detection_count():
    artifact = make_artifact(
        num_frames=3, detected_every=2, hands=("Left", "Right")
    )

    assert artifact.detected.shape == (3, NUM_HANDS)
    assert artifact.image_landmarks.shape == (
        3,
        NUM_HANDS,
        NUM_LANDMARKS,
        3,
    )
    assert artifact.num_detected == 2
    assert np.all(artifact.detected[0])
