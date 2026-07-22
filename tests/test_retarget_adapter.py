"""Tests for dex adapter coordinate conversion helpers."""

from __future__ import annotations

import numpy as np

from hand_retarget.retarget.dex_adapter import (
    build_ref_value,
    estimate_frame_from_hand_points,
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


def test_wrist_base_pose_uses_robust_palm_frame():
    points = _sample_world_landmarks()
    points[13] = np.array([-0.01, 0.035, 0.001], dtype=np.float32)
    points[17] = np.array([-0.03, 0.015, -0.001], dtype=np.float32)
    position, quaternion = wrist_base_pose_from_world(points, "Right")
    np.testing.assert_array_equal(position, points[0])
    np.testing.assert_allclose(np.linalg.norm(quaternion), 1.0, atol=1e-6)


def test_palm_frame_is_stable_under_landmark_noise():
    points = np.zeros((21, 3), dtype=np.float32)
    points[[0, 5, 9, 13, 17]] = [
        [0.0, 0.0, 0.0],
        [-0.04, 0.06, 0.0],
        [-0.015, 0.075, 0.0],
        [0.015, 0.072, 0.0],
        [0.04, 0.055, 0.0],
    ]
    rng = np.random.default_rng(4)
    frames = []
    for _ in range(100):
        noisy = points.copy()
        noisy[[0, 5, 9, 13, 17]] += rng.normal(0.0, 0.001, (5, 3))
        frames.append(estimate_frame_from_hand_points(noisy))
    frames = np.asarray(frames)
    identities = np.swapaxes(frames, 1, 2) @ frames
    expected_identities = np.broadcast_to(np.eye(3), identities.shape)
    np.testing.assert_allclose(identities, expected_identities, atol=1e-5)
    assert np.min(np.abs(frames[:, 2, 1])) > 0.95
    assert np.all(frames[:, 0, 2] < 0.0)
