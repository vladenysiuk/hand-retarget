"""Estimate carrier positions and stabilize wrist orientation trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
WRJ1_LIMIT = (-0.698132, 0.488692)
WRJ2_LIMIT = (-0.523599, 0.174533)


@dataclass(frozen=True)
class BaseMotionSettings:
    """Tuning parameters for conservative image-driven carrier positions."""

    image_xy_scale: float = 0.35
    depth_scale: float = 0.06
    max_depth_offset: float = 0.08
    smoothing_window: int = 7
    outlier_z_score: float = 5.0


@dataclass(frozen=True)
class BaseReference:
    wrist_xy: np.ndarray
    palm_span: float


@dataclass(frozen=True)
class WristRotationSettings:
    """Tuning parameters for symmetric offline SO(3) filtering."""

    smoothing_window: int = 7
    outlier_z_score: float = 5.0


def reference_from_hand_image(image_landmarks: np.ndarray) -> BaseReference:
    """Capture initial normalized wrist position and apparent palm size."""
    points = _validate_hand_points(image_landmarks)
    return BaseReference(
        wrist_xy=points[0, :2].copy(),
        palm_span=max(_palm_span(points), 1e-4),
    )


def estimate_base_position(
    hand_image_landmarks: np.ndarray,
    reference: BaseReference,
    default_position: np.ndarray,
    *,
    settings: BaseMotionSettings | None = None,
) -> np.ndarray:
    """Estimate conservative XYZ carrier displacement from normalized image landmarks."""
    cfg = settings or BaseMotionSettings()
    points = _validate_hand_points(hand_image_landmarks)
    position = np.asarray(default_position, dtype=np.float32).copy()
    if position.shape != (3,):
        raise ValueError("default_position must have shape (3,).")
    delta_xy = points[0, :2] - reference.wrist_xy
    position[0] += float(delta_xy[0]) * cfg.image_xy_scale
    position[1] -= float(delta_xy[1]) * cfg.image_xy_scale
    current_span = max(_palm_span(points), 1e-4)
    depth_offset = cfg.depth_scale * (reference.palm_span / current_span - 1.0)
    position[2] += float(
        np.clip(depth_offset, -cfg.max_depth_offset, cfg.max_depth_offset)
    )
    return position


def stabilize_base_trajectory(
    position: np.ndarray,
    valid: np.ndarray,
    timestamps_ms: np.ndarray,
    *,
    settings: BaseMotionSettings | None = None,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Reject position spikes, interpolate gaps, and apply symmetric smoothing."""
    cfg = settings or BaseMotionSettings()
    values = np.asarray(position, dtype=np.float32).copy()
    mask = np.asarray(valid, dtype=bool)
    timestamps = np.asarray(timestamps_ms, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("position must have shape (T, 3).")
    if mask.shape != (values.shape[0],):
        raise ValueError("valid must have shape (T,).")
    if timestamps.shape != (values.shape[0],):
        raise ValueError("timestamps_ms must have shape (T,).")
    raw = values.copy()
    outliers = _reject_position_outliers(values, mask, cfg.outlier_z_score)
    accepted = mask & ~outliers
    _fill_position_gaps(values, accepted)
    values = _smooth_components(values, cfg.smoothing_window)
    diagnostics: dict[str, float | int] = {
        "base_position_outlier_frames": int(np.count_nonzero(outliers)),
        "base_position_interpolated_frames": int(np.count_nonzero(~accepted)),
        "raw_position_jerk": _mean_position_jerk(raw, timestamps),
        "filtered_position_jerk": _mean_position_jerk(values, timestamps),
    }
    return values.astype(np.float32), diagnostics


def stabilize_wrist_trajectory(
    quaternion: np.ndarray,
    valid: np.ndarray,
    *,
    settings: WristRotationSettings | None = None,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Reject isolated angular spikes, fill gaps with SLERP, and smooth on SO(3)."""
    cfg = settings or WristRotationSettings()
    values = np.asarray(quaternion, dtype=np.float32).copy()
    mask = np.asarray(valid, dtype=bool).copy()
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError("quaternion must have shape (T, 4).")
    if mask.shape != (values.shape[0],):
        raise ValueError("valid must have shape (T,).")

    raw = values.copy()
    outliers = _reject_angular_outliers(values, mask, cfg.outlier_z_score)
    accepted = mask & ~outliers
    _fill_quaternion_gaps(values, accepted)
    values = _smooth_quaternions_geodesic(values, cfg.smoothing_window)
    _ensure_quaternion_continuity(values)
    raw_axis = _mean_axis_angular_motion(raw)
    filtered_axis = _mean_axis_angular_motion(values)
    diagnostics: dict[str, float | int] = {
        "wrist_angular_outlier_frames": int(np.count_nonzero(outliers)),
        "wrist_interpolated_frames": int(np.count_nonzero(~accepted)),
        "raw_angular_step_degrees": _mean_angular_step_degrees(raw),
        "filtered_angular_step_degrees": _mean_angular_step_degrees(values),
        "raw_angular_motion_x_degrees": raw_axis[0],
        "raw_angular_motion_y_degrees": raw_axis[1],
        "raw_angular_motion_z_degrees": raw_axis[2],
        "filtered_angular_motion_x_degrees": filtered_axis[0],
        "filtered_angular_motion_y_degrees": filtered_axis[1],
        "filtered_angular_motion_z_degrees": filtered_axis[2],
    }
    return values.astype(np.float32), diagnostics


def mount_wrist_trajectory(
    quaternion: np.ndarray,
    valid: np.ndarray,
    mount_quaternion: np.ndarray,
    *,
    settings: WristRotationSettings | None = None,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Anchor the first reliable wrist orientation at a fixed scene mount."""
    relative, diagnostics = relative_wrist_trajectory(
        quaternion,
        valid,
        settings=settings,
    )
    mount = _normalize_quaternion(mount_quaternion)
    if relative.shape[0] == 0:
        return relative.copy(), diagnostics
    scene = np.stack([_quat_multiply(mount, value) for value in relative])
    _ensure_quaternion_continuity(scene)
    return scene.astype(np.float32), diagnostics


def relative_wrist_trajectory(
    quaternion: np.ndarray,
    valid: np.ndarray,
    *,
    settings: WristRotationSettings | None = None,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Return stabilized wrist rotations relative to the first reliable frame."""
    raw = np.asarray(quaternion, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool)
    stabilized, diagnostics = stabilize_wrist_trajectory(raw, mask, settings=settings)
    good = np.flatnonzero(
        mask
        & np.isfinite(raw).all(axis=1)
        & (np.linalg.norm(np.where(np.isfinite(raw), raw, 0.0), axis=1) > 1e-8)
    )
    if good.size == 0:
        return np.tile(IDENTITY_QUAT, (raw.shape[0], 1)), diagnostics

    reference = stabilized[int(good[0])]
    inverse_reference = _quat_inverse(reference)
    relative = np.stack([_quat_multiply(inverse_reference, value) for value in stabilized])
    _ensure_quaternion_continuity(relative)
    return relative.astype(np.float32), diagnostics


def shadow_wrist_joint_angles(
    relative_quaternion: np.ndarray,
) -> tuple[np.ndarray, dict[str, int]]:
    """Project relative rotations onto Shadow's WRJ2-then-WRJ1 kinematic chain."""
    values = np.asarray(relative_quaternion, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError("relative_quaternion must have shape (T, 4).")
    angles = np.zeros((values.shape[0], 2), dtype=np.float32)
    wrj1_clipped = 0
    wrj2_clipped = 0
    for index, quaternion_value in enumerate(values):
        rotation = _quat_to_rotation_matrix(quaternion_value)
        raw_wrj1 = float(np.arctan2(-rotation[1, 2], rotation[1, 1]))
        raw_wrj2 = float(np.arctan2(-rotation[2, 0], rotation[0, 0]))
        wrj1 = float(np.clip(raw_wrj1, *WRJ1_LIMIT))
        wrj2 = float(np.clip(raw_wrj2, *WRJ2_LIMIT))
        wrj1_clipped += int(not np.isclose(raw_wrj1, wrj1))
        wrj2_clipped += int(not np.isclose(raw_wrj2, wrj2))
        angles[index] = [wrj2, wrj1]
    return angles, {
        "wrj1_clipped_frames": wrj1_clipped,
        "wrj2_clipped_frames": wrj2_clipped,
    }


def _validate_hand_points(points: np.ndarray) -> np.ndarray:
    result = np.asarray(points, dtype=np.float32)
    if result.shape != (21, 3) or not np.isfinite(result).all():
        raise ValueError("Expected finite hand image landmarks with shape (21, 3).")
    return result


def _palm_span(points: np.ndarray) -> float:
    return float(np.linalg.norm(points[5, :2] - points[17, :2]))


def _reject_position_outliers(
    position: np.ndarray,
    valid: np.ndarray,
    z_score: float,
) -> np.ndarray:
    outliers = np.zeros(position.shape[0], dtype=bool)
    indices = np.flatnonzero(valid & np.isfinite(position).all(axis=1))
    if indices.size < 5:
        return outliers
    steps = np.linalg.norm(np.diff(position[indices], axis=0), axis=1)
    median = float(np.median(steps))
    mad = float(np.median(np.abs(steps - median)))
    threshold = median + max(z_score, 1.0) * max(1.4826 * mad, 1e-5)
    for offset in range(1, indices.size - 1):
        if steps[offset - 1] <= threshold or steps[offset] <= threshold:
            continue
        candidate = int(indices[offset])
        midpoint = 0.5 * (position[indices[offset - 1]] + position[indices[offset + 1]])
        if np.linalg.norm(position[candidate] - midpoint) > threshold:
            outliers[candidate] = True
    return outliers


def _fill_position_gaps(position: np.ndarray, valid: np.ndarray) -> None:
    good = np.flatnonzero(valid & np.isfinite(position).all(axis=1))
    if good.size == 0:
        position[:] = 0.0
        return
    frames = np.arange(position.shape[0])
    for component in range(3):
        position[:, component] = np.interp(
            frames,
            good,
            position[good, component],
        )


def _smooth_components(values: np.ndarray, window: int) -> np.ndarray:
    if values.shape[0] < 3 or window <= 1:
        return values.copy()
    size = min(int(window), values.shape[0])
    if size % 2 == 0:
        size -= 1
    if size <= 1:
        return values.copy()
    half = size // 2
    ramp = np.arange(1, half + 2, dtype=np.float32)
    kernel = np.concatenate([ramp, ramp[-2::-1]])
    kernel /= kernel.sum()
    padded = np.pad(values, ((half, half), (0, 0)), mode="edge")
    return np.stack(
        [
            np.convolve(padded[:, component], kernel, mode="valid")
            for component in range(values.shape[1])
        ],
        axis=1,
    ).astype(np.float32)


def _mean_position_jerk(position: np.ndarray, timestamps_ms: np.ndarray) -> float:
    finite = np.isfinite(position).all(axis=1)
    if position.shape[0] < 4 or np.count_nonzero(finite) < 4:
        return 0.0
    filled = position.copy()
    frames = np.arange(position.shape[0])
    good = np.flatnonzero(finite)
    for component in range(3):
        filled[:, component] = np.interp(
            frames,
            good,
            filled[good, component],
        )
    dt = np.diff(timestamps_ms.astype(np.float64)) / 1000.0
    positive = dt[dt > 0]
    sample_dt = float(np.median(positive)) if positive.size else 1.0 / 30.0
    jerk = np.diff(filled.astype(np.float64), n=3, axis=0) / max(sample_dt**3, 1e-9)
    return float(np.mean(np.linalg.norm(jerk, axis=1))) if jerk.size else 0.0


def _normalize_quaternion(quaternion: np.ndarray) -> np.ndarray:
    value = np.asarray(quaternion, dtype=np.float64)
    if value.shape != (4,) or not np.isfinite(value).all():
        raise ValueError("Expected a finite quaternion with shape (4,).")
    norm = float(np.linalg.norm(value))
    if norm <= 1e-12:
        raise ValueError("Quaternion norm must be non-zero.")
    return value / norm


def _quat_to_rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = _normalize_quaternion(quaternion)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _normalized_quaternions(quaternion: np.ndarray) -> np.ndarray:
    values = np.asarray(quaternion, dtype=np.float64).copy()
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def _quat_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = left
    w2, x2, y2, z2 = right
    result = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )
    return result / max(float(np.linalg.norm(result)), 1e-12)


def _quat_inverse(quaternion: np.ndarray) -> np.ndarray:
    result = _normalize_quaternion(quaternion).copy()
    result[1:] *= -1.0
    return result


def _quat_slerp(left: np.ndarray, right: np.ndarray, alpha: float) -> np.ndarray:
    a = _normalize_quaternion(left)
    b = _normalize_quaternion(right)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return _normalize_quaternion(a + alpha * (b - a))
    angle = float(np.arccos(dot))
    return (
        np.sin((1.0 - alpha) * angle) * a + np.sin(alpha * angle) * b
    ) / np.sin(angle)


def _quaternion_distance(left: np.ndarray, right: np.ndarray) -> float:
    dot = abs(float(np.dot(_normalize_quaternion(left), _normalize_quaternion(right))))
    return float(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))


def _ensure_quaternion_continuity(quaternion: np.ndarray) -> None:
    for index in range(1, quaternion.shape[0]):
        if float(np.dot(quaternion[index - 1], quaternion[index])) < 0.0:
            quaternion[index] *= -1.0


def _reject_angular_outliers(
    quaternion: np.ndarray,
    valid: np.ndarray,
    z_score: float,
) -> np.ndarray:
    outliers = np.zeros(quaternion.shape[0], dtype=bool)
    finite = np.isfinite(quaternion).all(axis=1)
    safe = np.where(finite[:, None], quaternion, 0.0)
    indices = np.flatnonzero(valid & finite & (np.linalg.norm(safe, axis=1) > 1e-8))
    if indices.size < 5:
        return outliers
    values = _normalized_quaternions(quaternion[indices])
    _ensure_quaternion_continuity(values)
    pairs = zip(values[:-1], values[1:], strict=True)
    steps = np.array([_quaternion_distance(left, right) for left, right in pairs])
    median = float(np.median(steps))
    mad = float(np.median(np.abs(steps - median)))
    threshold = median + max(z_score, 1.0) * max(1.4826 * mad, np.deg2rad(0.1))
    for offset in range(1, indices.size - 1):
        if steps[offset - 1] <= threshold or steps[offset] <= threshold:
            continue
        expected = _quat_slerp(values[offset - 1], values[offset + 1], 0.5)
        neighbor_step = _quaternion_distance(values[offset - 1], values[offset + 1])
        if _quaternion_distance(values[offset], expected) > threshold:
            if neighbor_step <= threshold:
                outliers[int(indices[offset])] = True
    return outliers


def _fill_quaternion_gaps(quaternion: np.ndarray, valid: np.ndarray) -> None:
    finite = np.isfinite(quaternion).all(axis=1)
    safe = np.where(finite[:, None], quaternion, 0.0)
    good = np.flatnonzero(valid & finite & (np.linalg.norm(safe, axis=1) > 1e-8))
    if good.size == 0:
        quaternion[:] = IDENTITY_QUAT
        return
    values = _normalized_quaternions(quaternion[good])
    _ensure_quaternion_continuity(values)
    quaternion[: good[0]] = values[0]
    quaternion[good[-1] + 1 :] = values[-1]
    quaternion[good] = values
    for offset in range(good.size - 1):
        start = int(good[offset])
        end = int(good[offset + 1])
        for frame in range(start + 1, end):
            alpha = (frame - start) / (end - start)
            quaternion[frame] = _quat_slerp(values[offset], values[offset + 1], alpha)
    _ensure_quaternion_continuity(quaternion)


def _quat_log_vector(quaternion: np.ndarray) -> np.ndarray:
    value = _normalize_quaternion(quaternion)
    if value[0] < 0.0:
        value = -value
    vector_norm = float(np.linalg.norm(value[1:]))
    if vector_norm <= 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * np.arctan2(vector_norm, float(np.clip(value[0], -1.0, 1.0)))
    return value[1:] * (angle / vector_norm)


def _quat_exp_vector(rotation_vector: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rotation_vector))
    if angle <= 1e-12:
        return IDENTITY_QUAT.astype(np.float64)
    half = 0.5 * angle
    return np.concatenate(([np.cos(half)], rotation_vector * (np.sin(half) / angle)))


def _smooth_quaternions_geodesic(quaternion: np.ndarray, window: int) -> np.ndarray:
    values = _normalized_quaternions(quaternion)
    _ensure_quaternion_continuity(values)
    if values.shape[0] < 3 or window <= 1:
        return values.astype(np.float32)
    size = min(int(window), values.shape[0])
    if size % 2 == 0:
        size -= 1
    if size <= 1:
        return values.astype(np.float32)
    half = size // 2
    ramp = np.arange(1, half + 2, dtype=np.float64)
    kernel = np.concatenate([ramp, ramp[-2::-1]])
    kernel /= kernel.sum()
    result = np.empty_like(values)
    for index, center in enumerate(values):
        offset = np.zeros(3, dtype=np.float64)
        inverse = _quat_inverse(center)
        for kernel_index, delta in enumerate(range(-half, half + 1)):
            sample = values[int(np.clip(index + delta, 0, values.shape[0] - 1))]
            relative = _quat_multiply(inverse, sample)
            offset += kernel[kernel_index] * _quat_log_vector(relative)
        result[index] = _quat_multiply(center, _quat_exp_vector(offset))
    _ensure_quaternion_continuity(result)
    return result.astype(np.float32)


def _mean_angular_step_degrees(quaternion: np.ndarray) -> float:
    finite = np.isfinite(quaternion).all(axis=1)
    values = quaternion[finite]
    if values.shape[0] < 2:
        return 0.0
    pairs = zip(values[:-1], values[1:], strict=True)
    steps = [_quaternion_distance(left, right) for left, right in pairs]
    return float(np.rad2deg(np.mean(steps)))


def _mean_axis_angular_motion(quaternion: np.ndarray) -> tuple[float, float, float]:
    finite = np.isfinite(quaternion).all(axis=1)
    values = _normalized_quaternions(quaternion[finite])
    if values.shape[0] < 2:
        return (0.0, 0.0, 0.0)
    _ensure_quaternion_continuity(values)
    motion = []
    for left, right in zip(values[:-1], values[1:], strict=True):
        motion.append(_quat_log_vector(_quat_multiply(_quat_inverse(left), right)))
    means = np.rad2deg(np.mean(np.abs(motion), axis=0))
    return float(means[0]), float(means[1]), float(means[2])
