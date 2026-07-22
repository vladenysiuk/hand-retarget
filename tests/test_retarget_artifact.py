"""Tests for RetargetArtifact serialization and validation."""

from __future__ import annotations

import numpy as np
import pytest

from hand_retarget.retarget.artifact import RetargetArtifact


def test_retarget_artifact_round_trip(tmp_path):
    t = 6
    qpos = np.random.randn(t, 2, 5).astype(np.float32)
    valid = np.array([[True, False]] * t, dtype=bool)
    base_pos = np.random.randn(t, 2, 3).astype(np.float32)
    base_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (t, 2, 1))
    base_valid = np.ones((t, 2), dtype=bool)
    artifact = RetargetArtifact(
        timestamps_ms=np.arange(t, dtype=np.int64),
        qpos=qpos,
        valid=valid,
        base_pos=base_pos,
        base_quat=base_quat,
        base_valid=base_valid,
        joint_names={"Left": [f"j{i}" for i in range(5)], "Right": [f"j{i}" for i in range(5)]},
        metadata={"embodiment": "shadow"},
    )
    npz_path, json_path = artifact.save(tmp_path)

    loaded = RetargetArtifact.load(npz_path)
    assert json_path.is_file()
    np.testing.assert_array_equal(loaded.timestamps_ms, artifact.timestamps_ms)
    np.testing.assert_allclose(loaded.qpos, artifact.qpos)
    np.testing.assert_array_equal(loaded.valid, artifact.valid)
    np.testing.assert_allclose(loaded.base_pos, artifact.base_pos)
    np.testing.assert_allclose(loaded.base_quat, artifact.base_quat)
    np.testing.assert_array_equal(loaded.base_valid, artifact.base_valid)
    assert loaded.metadata["embodiment"] == "shadow"


def test_retarget_artifact_shape_validation():
    with pytest.raises(ValueError):
        RetargetArtifact(
            timestamps_ms=np.arange(3),
            qpos=np.zeros((3, 2), dtype=np.float32),
            valid=np.zeros((3, 2), dtype=bool),
        )


def test_retarget_artifact_load_backward_compatible_without_base_arrays(tmp_path):
    t = 4
    npz = tmp_path / "retargeted_joints.npz"
    np.savez_compressed(
        npz,
        timestamps_ms=np.arange(t, dtype=np.int64),
        qpos=np.zeros((t, 2, 3), dtype=np.float32),
        valid=np.ones((t, 2), dtype=bool),
    )
    loaded = RetargetArtifact.load(npz)
    assert loaded.base_pos is None
    assert loaded.base_quat is None
    assert loaded.base_valid is None
