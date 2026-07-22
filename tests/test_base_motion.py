"""Tests for fixed-mount wrist orientation stabilization."""

from __future__ import annotations

import numpy as np

from hand_retarget.retarget.base_motion import (
    BaseMotionSettings,
    WristRotationSettings,
    estimate_base_position,
    mount_wrist_trajectory,
    reference_from_hand_image,
    relative_wrist_trajectory,
    shadow_wrist_joint_angles,
    stabilize_base_trajectory,
    stabilize_wrist_trajectory,
)

MOUNT = np.array([np.sqrt(0.5), 0.0, 0.0, -np.sqrt(0.5)], dtype=np.float32)


def _z_rotation(degrees: float) -> np.ndarray:
    half = np.deg2rad(degrees) / 2.0
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float32)


def _shadow_wrist_quaternion(wrj2: float, wrj1: float) -> np.ndarray:
    cy, sy = np.cos(wrj2 / 2.0), np.sin(wrj2 / 2.0)
    cx, sx = np.cos(wrj1 / 2.0), np.sin(wrj1 / 2.0)
    return np.array([cy * cx, cy * sx, sy * cx, -sy * sx], dtype=np.float32)


def test_image_position_starts_at_default_and_tracks_wrist():
    points = np.zeros((21, 3), dtype=np.float32)
    points[0, :2] = [0.4, 0.5]
    points[5, :2] = [0.35, 0.6]
    points[17, :2] = [0.45, 0.6]
    default = np.array([-0.12, 0.0, 0.0], dtype=np.float32)
    reference = reference_from_hand_image(points)
    np.testing.assert_array_equal(
        estimate_base_position(points, reference, default),
        default,
    )
    moved = points.copy()
    moved[:, :2] += [0.1, -0.2]
    tracked = estimate_base_position(moved, reference, default)
    np.testing.assert_allclose(tracked, [-0.085, 0.07, 0.0], atol=1e-6)


def test_position_filter_rejects_spike_and_fills_gap():
    count = 15
    position = np.zeros((count, 3), dtype=np.float32)
    position[:, 0] = np.linspace(0.0, 0.14, count)
    position[7] += [1.0, -1.0, 0.5]
    valid = np.ones(count, dtype=bool)
    valid[10:12] = False
    position[10:12] = np.nan
    filtered, diagnostics = stabilize_base_trajectory(
        position,
        valid,
        np.arange(count, dtype=np.int64) * 33,
        settings=BaseMotionSettings(smoothing_window=1),
    )
    assert diagnostics["base_position_outlier_frames"] == 1
    assert diagnostics["base_position_interpolated_frames"] == 3
    assert np.isfinite(filtered).all()
    np.testing.assert_allclose(filtered[:, 0], np.linspace(0.0, 0.14, count), atol=1e-6)


def test_sign_flips_are_normalized_and_continuous():
    quaternion = np.stack([_z_rotation(float(angle)) for angle in np.linspace(0, 60, 15)])
    quaternion[5:10] *= -1.0
    filtered, _ = stabilize_wrist_trajectory(
        quaternion,
        np.ones(15, dtype=bool),
        settings=WristRotationSettings(smoothing_window=1),
    )
    np.testing.assert_allclose(np.linalg.norm(filtered, axis=1), 1.0, atol=1e-6)
    assert np.all(np.sum(filtered[:-1] * filtered[1:], axis=1) >= 0.0)


def test_isolated_angular_spike_is_rejected():
    quaternion = np.tile(_z_rotation(0.0), (15, 1))
    quaternion[7] = _z_rotation(150.0)
    filtered, diagnostics = stabilize_wrist_trajectory(
        quaternion,
        np.ones(15, dtype=bool),
        settings=WristRotationSettings(smoothing_window=1),
    )
    assert diagnostics["wrist_angular_outlier_frames"] == 1
    np.testing.assert_allclose(filtered[7], _z_rotation(0.0), atol=1e-6)


def test_missing_span_is_filled_with_slerp():
    angles = np.linspace(0.0, 90.0, 7)
    quaternion = np.stack([_z_rotation(float(angle)) for angle in angles])
    valid = np.ones(7, dtype=bool)
    valid[2:5] = False
    quaternion[2:5] = np.nan
    filtered, diagnostics = stabilize_wrist_trajectory(
        quaternion,
        valid,
        settings=WristRotationSettings(smoothing_window=1),
    )
    expected = np.stack([_z_rotation(float(angle)) for angle in angles])
    np.testing.assert_allclose(np.abs(np.sum(filtered * expected, axis=1)), 1.0, atol=1e-5)
    assert diagnostics["wrist_interpolated_frames"] == 3


def test_mount_anchors_first_pose_and_preserves_sustained_rotation():
    angles = np.linspace(25.0, 145.0, 31)
    quaternion = np.stack([_z_rotation(float(angle)) for angle in angles])
    mounted, diagnostics = mount_wrist_trajectory(
        quaternion,
        np.ones(31, dtype=bool),
        MOUNT,
        settings=WristRotationSettings(smoothing_window=7),
    )
    np.testing.assert_allclose(mounted[0], MOUNT, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(mounted, axis=1), 1.0, atol=1e-6)
    assert np.all(np.sum(mounted[:-1] * mounted[1:], axis=1) >= 0.0)
    assert abs(float(mounted[-1] @ MOUNT)) < 0.7
    assert diagnostics["wrist_angular_outlier_frames"] == 0


def test_relative_wrist_trajectory_anchors_first_reliable_frame_to_identity():
    quaternion = np.stack([_z_rotation(20.0), _z_rotation(40.0), _z_rotation(60.0)])
    relative, _ = relative_wrist_trajectory(
        quaternion,
        np.ones(3, dtype=bool),
        settings=WristRotationSettings(smoothing_window=1),
    )
    np.testing.assert_allclose(relative[0], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
    assert abs(float(relative[-1] @ relative[0])) < 0.95

def test_shadow_wrist_decomposition_identity_and_limits():
    quaternion = np.stack(
        [
            _shadow_wrist_quaternion(0.0, 0.0),
            _shadow_wrist_quaternion(-0.2, 0.3),
            _shadow_wrist_quaternion(1.0, 1.0),
        ]
    )
    angles, clipping = shadow_wrist_joint_angles(quaternion)
    np.testing.assert_allclose(angles[0], [0.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(angles[1], [-0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(angles[2], [0.174533, 0.488692], atol=1e-6)
    assert clipping == {"wrj1_clipped_frames": 1, "wrj2_clipped_frames": 1}

