"""Tests for dex adapter coordinate conversion helpers."""

from __future__ import annotations

import numpy as np

from hand_retarget.retarget.dex_adapter import (
    build_ref_value,
    world_landmarks_to_mano,
    wrist_base_pose_from_world,
)


def _sample_world_landmarks() -> np.ndarray:
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(21, 3)).astype(np.float32) * 0.01
    pts[0] = 0.0
    pts[5] = np.array([0.03, 0.01, 0.0], dtype=np.float32)
    pts[9] = np.array([0.01, 0.04, 0.0], dtype=np.float32)
    return pts


def test_world_landmarks_to_mano_returns_centered_points():
    pts = _sample_world_landmarks()
    right = world_landmarks_to_mano(pts, "Right")
    left = world_landmarks_to_mano(pts, "Left")

    assert right.shape == (21, 3)
    assert left.shape == (21, 3)
    np.testing.assert_allclose(right[0], np.zeros(3), atol=1e-6)
    np.testing.assert_allclose(left[0], np.zeros(3), atol=1e-6)


def test_build_ref_value_position_and_vector():
    joint_pos = np.arange(21 * 3, dtype=np.float32).reshape(21, 3)
    pos_idx = np.array([0, 4, 8], dtype=np.int64)
    vec_idx = np.array([[0, 0, 0], [4, 8, 12]], dtype=np.int64)

    pos_ref = build_ref_value(joint_pos, "POSITION", pos_idx)
    vec_ref = build_ref_value(joint_pos, "DEXPILOT", vec_idx)

    np.testing.assert_array_equal(pos_ref, joint_pos[pos_idx])
    np.testing.assert_array_equal(
        vec_ref,
        joint_pos[vec_idx[1, :], :] - joint_pos[vec_idx[0, :], :],
    )


def test_wrist_base_pose_from_world_returns_quaternion():
    pts = _sample_world_landmarks()
    pos, quat = wrist_base_pose_from_world(pts, "Right")
    assert pos.shape == (3,)
    assert quat.shape == (4,)
    np.testing.assert_allclose(pos, pts[0], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(quat), 1.0, atol=1e-5)
