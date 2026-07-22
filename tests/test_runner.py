"""Tests for fixed-carrier retarget trajectory assembly."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from hand_retarget.pose.artifact import LandmarkArtifact, empty_frame_arrays
from hand_retarget.retarget import runner


class _FakeRetargeter:
    def __init__(self) -> None:
        self.optimizer = SimpleNamespace(
            robot=SimpleNamespace(dof_joint_names=["WRJ2", "WRJ1", "finger"]),
            target_link_human_indices=np.array([0]),
            retargeting_type="POSITION",
        )

    def retarget(self, value: np.ndarray) -> np.ndarray:
        del value
        return np.array([0.11, -0.22, 0.75], dtype=np.float32)


def _rotated_palm(degrees: float) -> np.ndarray:
    palm = np.array(
        [
            [0.0, 0.0, 0.0],
            [-0.04, 0.06, 0.0],
            [-0.015, 0.075, 0.0],
            [0.015, 0.072, 0.0],
            [0.04, 0.055, 0.0],
        ],
        dtype=np.float32,
    )
    angle = np.deg2rad(degrees)
    rotation_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(angle), -np.sin(angle)],
            [0.0, np.sin(angle), np.cos(angle)],
        ],
        dtype=np.float32,
    )
    side_angle = 0.6 * angle
    rotation_y = np.array(
        [
            [np.cos(side_angle), 0.0, np.sin(side_angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(side_angle), 0.0, np.cos(side_angle)],
        ],
        dtype=np.float32,
    )
    return palm @ (rotation_y @ rotation_x).T


def test_runner_uses_fixed_mounts_and_dynamic_wrist_rotation(monkeypatch):
    count = 5
    arrays = empty_frame_arrays(count)
    arrays["timestamps_ms"] = np.arange(count, dtype=np.int64) * 33
    arrays["detected"][:] = True
    arrays["image_landmarks"][:] = 0.0
    arrays["world_landmarks"][:] = 0.0
    for frame, angle in enumerate([0.0, 30.0, 60.0, 90.0, 120.0]):
        arrays["image_landmarks"][frame, :, :, 0] = frame * 0.2
        arrays["image_landmarks"][frame, :, :, 1] = 1.0 - frame * 0.1
        for slot in range(2):
            arrays["world_landmarks"][frame, slot, [0, 5, 9, 13, 17]] = _rotated_palm(
                angle
            )
    arrays["detected"][2] = False
    arrays["world_landmarks"][2] = np.nan
    artifact = LandmarkArtifact(**arrays)
    monkeypatch.setattr(runner, "_build_retargeting", lambda *_args: _FakeRetargeter())

    fixed = runner.run_retarget(
        artifact,
        config=runner.RetargetConfig(download_assets=False, wrist_smoothing_window=1),
    )
    tracked = runner.run_retarget(
        artifact,
        config=runner.RetargetConfig(
            download_assets=False,
            fix_forearms_in_place=False,
            wrist_smoothing_window=1,
        ),
    )

    expected_position = np.broadcast_to(runner.DEFAULT_BASE_POS, fixed.base_pos.shape)
    np.testing.assert_array_equal(fixed.base_pos, expected_position)
    np.testing.assert_allclose(tracked.base_pos[0], runner.DEFAULT_BASE_POS, atol=1e-7)
    assert np.all(tracked.base_pos[-1, :, 0] > tracked.base_pos[0, :, 0])
    assert np.isfinite(tracked.base_pos).all()
    expected_mount = np.broadcast_to(runner.CAMERA_FACING_MOUNT_QUAT, (2, 4))
    expected_fixed_quat = np.broadcast_to(expected_mount, fixed.base_quat.shape)
    np.testing.assert_array_equal(fixed.base_quat, expected_fixed_quat)
    np.testing.assert_allclose(tracked.base_quat[0], expected_mount, atol=1e-6)
    assert np.all(
        np.abs(np.sum(tracked.base_quat[0] * tracked.base_quat[-1], axis=1)) < 0.7
    )
    assert np.all(np.abs(fixed.qpos[-1, :, :2] - fixed.qpos[0, :, :2]) > 1e-3)
    assert np.any(np.abs(fixed.qpos[2, :, :2]) > 1e-3)
    assert np.all(fixed.qpos[:, :, 0] >= -0.523599)
    assert np.all(fixed.qpos[:, :, 0] <= 0.174533)
    assert np.all(fixed.qpos[:, :, 1] >= -0.698132)
    assert np.all(fixed.qpos[:, :, 1] <= 0.488692)
    np.testing.assert_array_equal(tracked.qpos[:, :, :2], 0.0)
    np.testing.assert_allclose(fixed.qpos[:, :, 2], 0.75)
    np.testing.assert_allclose(tracked.qpos[:, :, 2], 0.75)
    assert np.all(fixed.base_valid)
    assert np.all(tracked.base_valid)
    assert fixed.valid[:, 0].tolist() == [True, True, False, True, True]
    np.testing.assert_array_equal(fixed.qpos[2, :, 2], fixed.qpos[1, :, 2])
    assert fixed.metadata["base_position_mode"] == "fixed"
    assert fixed.metadata["wrist_rotation_target"] == "internal-joints"
    assert fixed.metadata["wrist_rotation_joint_names"] == ["WRJ2", "WRJ1"]
    assert "left_wrj1_clipped_frames" in fixed.metadata
    assert "left_wrj2_clipped_frames" in fixed.metadata
    assert "left_base_position_interpolated_frames" not in fixed.metadata
    assert tracked.metadata["base_position_mode"] == "tracked"
    assert tracked.metadata["wrist_rotation_target"] == "carrier"
    assert tracked.metadata["left_base_position_interpolated_frames"] == 1
    assert fixed.metadata["left_raw_wrist_valid_frames"] == 4
    assert fixed.metadata["right_raw_wrist_valid_frames"] == 4
    assert fixed.metadata["left_wrist_interpolated_frames"] == 1
    assert fixed.metadata["right_wrist_interpolated_frames"] == 1


def test_tracked_mode_falls_back_for_side_without_detections(monkeypatch):
    arrays = empty_frame_arrays(3)
    arrays["timestamps_ms"] = np.arange(3, dtype=np.int64) * 33
    arrays["detected"][:, 1] = True
    arrays["image_landmarks"][:, 1] = 0.5
    arrays["world_landmarks"][:, 1] = 0.0
    for frame in range(3):
        arrays["world_landmarks"][frame, 1, [0, 5, 9, 13, 17]] = _rotated_palm(0.0)
    artifact = LandmarkArtifact(**arrays)
    monkeypatch.setattr(runner, "_build_retargeting", lambda *_args: _FakeRetargeter())

    result = runner.run_retarget(
        artifact,
        config=runner.RetargetConfig(
            download_assets=False,
            fix_forearms_in_place=False,
            wrist_smoothing_window=1,
        ),
    )

    expected_left = np.broadcast_to(runner.DEFAULT_BASE_POS[0], result.base_pos[:, 0].shape)
    np.testing.assert_array_equal(result.base_pos[:, 0], expected_left)
    assert np.all(result.base_valid)
    assert result.metadata["left_raw_base_position_valid_frames"] == 0
    assert result.metadata["left_base_position_interpolated_frames"] == 3


class _FakeAllegroRetargeter:
    def __init__(self) -> None:
        self.optimizer = SimpleNamespace(
            robot=SimpleNamespace(dof_joint_names=["joint_0", "joint_1", "joint_2"]),
            target_link_human_indices=np.array([0]),
            retargeting_type="POSITION",
        )

    def retarget(self, value: np.ndarray) -> np.ndarray:
        del value
        return np.array([0.21, 0.32, 0.43], dtype=np.float32)


def test_runner_fixed_forearms_without_wrist_joints(monkeypatch):
    count = 3
    arrays = empty_frame_arrays(count)
    arrays["timestamps_ms"] = np.arange(count, dtype=np.int64) * 33
    arrays["detected"][:] = True
    arrays["world_landmarks"][:] = 0.0
    for frame in range(count):
        for slot in range(2):
            arrays["world_landmarks"][frame, slot, [0, 5, 9, 13, 17]] = _rotated_palm(15.0)
    artifact = LandmarkArtifact(**arrays)
    monkeypatch.setattr(runner, "_build_retargeting", lambda *_args: _FakeAllegroRetargeter())

    result = runner.run_retarget(
        artifact,
        config=runner.RetargetConfig(
            embodiment="allegro",
            download_assets=False,
            wrist_smoothing_window=1,
        ),
    )

    expected_position = np.broadcast_to(runner.DEFAULT_BASE_POS, result.base_pos.shape)
    np.testing.assert_array_equal(result.base_pos, expected_position)
    assert result.metadata["base_position_mode"] == "fixed"
    assert result.metadata["wrist_rotation_target"] == "none"
    assert result.metadata["wrist_rotation_mode"] == "none"
    assert "wrist_rotation_joint_names" not in result.metadata
    np.testing.assert_allclose(result.qpos[:, :, 0], 0.21)
    np.testing.assert_allclose(result.qpos[:, :, 1], 0.32)
    np.testing.assert_allclose(result.qpos[:, :, 2], 0.43)
