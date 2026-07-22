"""Adapters between this project's landmark artifact and dex-retargeting."""

from __future__ import annotations

from typing import Literal

import numpy as np

OPERATOR2MANO_RIGHT = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float32,
)

OPERATOR2MANO_LEFT = np.array(
    [
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float32,
)

HandLabel = Literal["Left", "Right"]


def world_landmarks_to_mano(world_landmarks: np.ndarray, hand_label: HandLabel) -> np.ndarray:
    """Convert MediaPipe world landmarks to wrist-centered MANO-like coordinates."""
    points = np.asarray(world_landmarks, dtype=np.float32)
    if points.shape != (21, 3):
        raise ValueError(f"Expected shape (21, 3), got {points.shape}.")

    points = points - points[0:1, :]
    wrist_frame = estimate_frame_from_hand_points(points)
    operator2mano = OPERATOR2MANO_RIGHT if hand_label == "Right" else OPERATOR2MANO_LEFT
    return points @ wrist_frame @ operator2mano


def wrist_base_pose_from_world(
    world_landmarks: np.ndarray,
    hand_label: HandLabel,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract wrist translation + orientation quaternion (wxyz) for scene driving."""
    points = np.asarray(world_landmarks, dtype=np.float32)
    if points.shape != (21, 3):
        raise ValueError(f"Expected shape (21, 3), got {points.shape}.")

    centered = points - points[0:1, :]
    wrist_frame = estimate_frame_from_hand_points(centered)
    operator2mano = OPERATOR2MANO_RIGHT if hand_label == "Right" else OPERATOR2MANO_LEFT
    rot_mat = wrist_frame @ operator2mano
    quat = rotation_matrix_to_quat_wxyz(rot_mat)
    pos = points[0].astype(np.float32)
    return pos, quat


def estimate_frame_from_hand_points(keypoint_3d_array: np.ndarray) -> np.ndarray:
    """Estimate a stable wrist frame from MediaPipe keypoints."""
    if keypoint_3d_array.shape != (21, 3):
        raise ValueError(f"Expected shape (21, 3), got {keypoint_3d_array.shape}.")
    points = keypoint_3d_array[[0, 5, 9], :]
    x_vector = points[0] - points[2]
    centered = points - np.mean(points, axis=0, keepdims=True)
    _, _, v = np.linalg.svd(centered)
    normal = v[2, :]

    x = x_vector - np.sum(x_vector * normal) * normal
    x_norm = np.linalg.norm(x)
    if x_norm <= 1e-8:
        raise ValueError("Degenerate wrist frame: index/middle landmarks are collinear.")
    x = x / x_norm
    z = np.cross(x, normal)
    z_norm = np.linalg.norm(z)
    if z_norm <= 1e-8:
        raise ValueError("Degenerate wrist frame: cross product vanished.")
    z = z / z_norm

    if np.sum(z * (centered[1] - centered[2])) < 0:
        normal *= -1.0
        z *= -1.0
    return np.stack([x, normal, z], axis=1).astype(np.float32)


def build_ref_value(
    joint_pos: np.ndarray,
    retargeting_type: str,
    target_indices: np.ndarray,
) -> np.ndarray:
    """Build dex-retargeting's per-frame reference value from MANO-frame joints."""
    if "POSITION" in retargeting_type.upper():
        return joint_pos[target_indices, :]
    origin_indices = target_indices[0, :]
    task_indices = target_indices[1, :]
    return joint_pos[task_indices, :] - joint_pos[origin_indices, :]


def rotation_matrix_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to MuJoCo quaternion order (w, x, y, z)."""
    r = np.asarray(rot, dtype=np.float32)
    if r.shape != (3, 3):
        raise ValueError(f"Expected shape (3, 3), got {r.shape}.")

    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    quat = np.array([w, x, y, z], dtype=np.float32)
    norm = float(np.linalg.norm(quat))
    if norm <= 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return quat / norm
