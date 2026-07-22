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
    """Extract wrist translation and robust palm orientation (wxyz)."""
    points = np.asarray(world_landmarks, dtype=np.float32)
    if points.shape != (21, 3):
        raise ValueError(f"Expected shape (21, 3), got {points.shape}.")
    centered = points - points[0:1]
    wrist_frame = estimate_frame_from_hand_points(centered)
    operator2mano = OPERATOR2MANO_RIGHT if hand_label == "Right" else OPERATOR2MANO_LEFT
    quaternion = rotation_matrix_to_quat_wxyz(wrist_frame @ operator2mano)
    return points[0].copy(), quaternion


def estimate_frame_from_hand_points(keypoint_3d_array: np.ndarray) -> np.ndarray:
    """Estimate a stable wrist frame from all five MediaPipe palm landmarks.

    The first axis follows the historical wrist-to-middle direction (pointing
    toward the wrist), while the third axis points from the pinky side toward
    the index side.  Fixing both signs from hand anatomy removes SVD's sign
    ambiguity and leaves the existing left/right operator matrices responsible
    for mirroring into the requested MANO convention.
    """
    if keypoint_3d_array.shape != (21, 3):
        raise ValueError(f"Expected shape (21, 3), got {keypoint_3d_array.shape}.")
    points = np.asarray(keypoint_3d_array[[0, 5, 9, 13, 17], :], dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError("Palm landmarks must be finite.")

    centered = points - np.mean(points, axis=0, keepdims=True)
    _, singular_values, vh = np.linalg.svd(centered, full_matrices=False)
    if singular_values[1] <= 1e-8:
        raise ValueError("Degenerate wrist frame: palm landmarks are collinear.")
    normal = vh[-1]

    knuckle_center = np.mean(points[1:], axis=0)
    x_vector = points[0] - knuckle_center
    x = x_vector - np.dot(x_vector, normal) * normal
    x_norm = np.linalg.norm(x)
    if x_norm <= 1e-8:
        raise ValueError("Degenerate wrist frame: wrist-to-knuckle axis vanished.")
    x = x / x_norm

    z = np.cross(x, normal)
    z_norm = np.linalg.norm(z)
    if z_norm <= 1e-8:
        raise ValueError("Degenerate wrist frame: cross product vanished.")
    z = z / z_norm

    lateral = points[1] - points[4]
    lateral -= np.dot(lateral, x) * x
    if np.dot(z, lateral) < 0:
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


def rotation_matrix_to_quat_wxyz(rotation: np.ndarray) -> np.ndarray:
    """Convert a proper 3x3 rotation matrix to a normalized wxyz quaternion."""
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"Expected shape (3, 3), got {matrix.shape}.")
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        values = [
            0.25 * scale,
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
        ]
    else:
        axis = int(np.argmax(np.diag(matrix)))
        next_axis = (axis + 1) % 3
        last_axis = (axis + 2) % 3
        scale = np.sqrt(
            1.0 + matrix[axis, axis] - matrix[next_axis, next_axis] - matrix[last_axis, last_axis]
        ) * 2.0
        vector = np.zeros(3, dtype=np.float64)
        vector[axis] = 0.25 * scale
        vector[next_axis] = (matrix[axis, next_axis] + matrix[next_axis, axis]) / scale
        vector[last_axis] = (matrix[axis, last_axis] + matrix[last_axis, axis]) / scale
        scalar = (matrix[last_axis, next_axis] - matrix[next_axis, last_axis]) / scale
        values = [scalar, *vector]
    quaternion = np.asarray(values, dtype=np.float64)
    quaternion /= max(float(np.linalg.norm(quaternion)), 1e-12)
    return quaternion.astype(np.float32)
