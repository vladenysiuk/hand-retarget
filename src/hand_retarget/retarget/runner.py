"""Run bilateral dex-retargeting from a LandmarkArtifact."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hand_retarget.pose.artifact import HAND_LABELS, LandmarkArtifact
from hand_retarget.retarget.artifact import RetargetArtifact
from hand_retarget.retarget.dex_adapter import (
    build_ref_value,
    world_landmarks_to_mano,
    wrist_base_pose_from_world,
)
from hand_retarget.retarget.embodiment import get_embodiment
from hand_retarget.sim.assets import resolve_dex_urdf_dir

DEFAULT_BASE_POS = np.array([[-0.12, 0.0, 0.0], [0.12, 0.0, 0.0]], dtype=np.float32)
IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


class RetargetRuntimeError(RuntimeError):
    """Raised when retargeting cannot run due to missing deps/config/assets."""


@dataclass(frozen=True)
class RetargetConfig:
    embodiment: str = "shadow"
    missing_policy: str = "hold"
    download_assets: bool = True
    base_motion_enabled: bool = True
    base_interp_max_gap_frames: int = 5
    base_hold_after_gap: bool = True
    base_pos_scale: float = 1.0


ProgressFn = Callable[[float, str], None]
logger = logging.getLogger(__name__)


def run_retarget(
    landmark_artifact: LandmarkArtifact,
    *,
    config: RetargetConfig | None = None,
    progress: ProgressFn | None = None,
) -> RetargetArtifact:
    """Retarget both hand slots to robot joints, preserving frame alignment."""
    cfg = config or RetargetConfig()
    embodiment = get_embodiment(cfg.embodiment)
    logger.info(
        "Retargeting start: embodiment=%s frames=%d missing_policy=%s",
        embodiment.name,
        landmark_artifact.num_frames,
        cfg.missing_policy,
    )

    def report(frac: float, msg: str) -> None:
        if progress is not None:
            progress(max(0.0, min(1.0, frac)), msg)

    report(0.0, "Preparing retargeting")
    left = _build_retargeting("Left", embodiment.name, cfg.download_assets)
    right = _build_retargeting("Right", embodiment.name, cfg.download_assets)
    retargeting_by_slot = [left, right]

    num_frames = landmark_artifact.num_frames
    left_joint_names = list(left.optimizer.robot.dof_joint_names)
    right_joint_names = list(right.optimizer.robot.dof_joint_names)
    if left_joint_names != right_joint_names:
        raise RetargetRuntimeError("Left/right retargeters exposed different joint name layouts.")
    joint_names = left_joint_names
    dof = len(joint_names)

    qpos = np.zeros((num_frames, len(HAND_LABELS), dof), dtype=np.float32)
    valid = np.zeros((num_frames, len(HAND_LABELS)), dtype=bool)
    last_qpos = [np.zeros(dof, dtype=np.float32), np.zeros(dof, dtype=np.float32)]
    has_last = [False, False]
    base_pos = np.full((num_frames, len(HAND_LABELS), 3), np.nan, dtype=np.float32)
    base_quat = np.full((num_frames, len(HAND_LABELS), 4), np.nan, dtype=np.float32)
    base_valid = np.zeros((num_frames, len(HAND_LABELS)), dtype=bool)
    missing_not_detected = [0, 0]
    missing_nan = [0, 0]
    retarget_errors = [0, 0]
    log_every = max(1, num_frames // 10)

    for t in range(num_frames):
        if (t + 1) % log_every == 0 or t == num_frames - 1:
            logger.info("Retargeting progress: %d/%d frames", t + 1, num_frames)
        if (t + 1) % 20 == 0 or t == num_frames - 1:
            report((t + 1) / max(1, num_frames), f"Retargeting frame {t + 1}/{num_frames}")
        for slot, hand_label in enumerate(HAND_LABELS):
            if not landmark_artifact.detected[t, slot]:
                missing_not_detected[slot] += 1
                _store_missing(qpos, valid, last_qpos, has_last, t, slot, cfg.missing_policy)
                continue

            world = landmark_artifact.world_landmarks[t, slot]
            if np.isnan(world).any():
                missing_nan[slot] += 1
                _store_missing(qpos, valid, last_qpos, has_last, t, slot, cfg.missing_policy)
                continue
            if cfg.base_motion_enabled:
                try:
                    wrist_pos, wrist_quat = wrist_base_pose_from_world(world, hand_label)
                    base_pos[t, slot] = wrist_pos
                    base_quat[t, slot] = wrist_quat
                    base_valid[t, slot] = True
                except Exception:
                    base_valid[t, slot] = False
            try:
                joint_pos = world_landmarks_to_mano(world, hand_label)  # (21, 3)
                retargeting = retargeting_by_slot[slot]
                indices = np.asarray(retargeting.optimizer.target_link_human_indices)
                rtype = str(retargeting.optimizer.retargeting_type)
                ref_value = build_ref_value(joint_pos, rtype, indices)
                result = np.asarray(retargeting.retarget(ref_value), dtype=np.float32)
                if result.shape != (dof,):
                    raise ValueError(f"Unexpected qpos shape {result.shape}, expected ({dof},).")
                qpos[t, slot] = result
                valid[t, slot] = True
                last_qpos[slot] = result
                has_last[slot] = True
            except Exception:
                retarget_errors[slot] += 1
                _store_missing(qpos, valid, last_qpos, has_last, t, slot, cfg.missing_policy)

    interp_counts = [0, 0]
    hold_counts = [0, 0]
    if cfg.base_motion_enabled:
        _normalize_base_positions(base_pos, base_valid, cfg.base_pos_scale)
        for slot in range(len(HAND_LABELS)):
            stats = _fill_base_pose_gaps(
                base_pos[:, slot, :],
                base_quat[:, slot, :],
                base_valid[:, slot],
                max_gap=cfg.base_interp_max_gap_frames,
                hold_after_gap=cfg.base_hold_after_gap,
                default_pos=DEFAULT_BASE_POS[slot],
            )
            interp_counts[slot] = stats["interpolated"]
            hold_counts[slot] = stats["held"]

    metadata = {
        "embodiment": embodiment.name,
        "missing_policy": cfg.missing_policy,
        "num_frames": num_frames,
        "left_valid_frames": int(np.count_nonzero(valid[:, 0])),
        "right_valid_frames": int(np.count_nonzero(valid[:, 1])),
        "base_motion_enabled": cfg.base_motion_enabled,
        "base_interp_max_gap_frames": cfg.base_interp_max_gap_frames,
        "base_hold_after_gap": cfg.base_hold_after_gap,
        "base_pos_scale": cfg.base_pos_scale,
        "left_base_valid_frames": (
            int(np.count_nonzero(base_valid[:, 0])) if cfg.base_motion_enabled else 0
        ),
        "right_base_valid_frames": (
            int(np.count_nonzero(base_valid[:, 1])) if cfg.base_motion_enabled else 0
        ),
        "left_base_interpolated_frames": interp_counts[0],
        "right_base_interpolated_frames": interp_counts[1],
        "left_base_held_frames": hold_counts[0],
        "right_base_held_frames": hold_counts[1],
    }
    logger.info(
        "Retargeting done: left_valid=%d right_valid=%d "
        "left_missing=(not_detected:%d nan:%d err:%d) "
        "right_missing=(not_detected:%d nan:%d err:%d)",
        metadata["left_valid_frames"],
        metadata["right_valid_frames"],
        missing_not_detected[0],
        missing_nan[0],
        retarget_errors[0],
        missing_not_detected[1],
        missing_nan[1],
        retarget_errors[1],
    )
    if cfg.base_motion_enabled:
        logger.info(
            "Base motion done: left_valid=%d right_valid=%d left_interp=%d right_interp=%d "
            "left_held=%d right_held=%d",
            metadata["left_base_valid_frames"],
            metadata["right_base_valid_frames"],
            metadata["left_base_interpolated_frames"],
            metadata["right_base_interpolated_frames"],
            metadata["left_base_held_frames"],
            metadata["right_base_held_frames"],
        )
    return RetargetArtifact(
        timestamps_ms=landmark_artifact.timestamps_ms,
        qpos=qpos,
        valid=valid,
        base_pos=base_pos if cfg.base_motion_enabled else None,
        base_quat=base_quat if cfg.base_motion_enabled else None,
        base_valid=base_valid if cfg.base_motion_enabled else None,
        joint_names={"Left": joint_names, "Right": joint_names},
        metadata=metadata,
    )


def _build_retargeting(hand_label: str, embodiment_name: str, download_assets: bool) -> Any:
    try:
        from dex_retargeting.constants import (
            HandType,
            RetargetingType,
            RobotName,
            get_default_config_path,
        )
        from dex_retargeting.retargeting_config import RetargetingConfig
    except ImportError as exc:
        raise RetargetRuntimeError(
            "dex-retargeting is not installed. "
            "Install optional deps with `pip install -e \".[retarget]\"`."
        ) from exc

    embodiment = get_embodiment(embodiment_name)
    urdf_root = resolve_dex_urdf_dir(download=download_assets) / "robots" / "hands"
    RetargetingConfig.set_default_urdf_dir(str(urdf_root))
    hand = HandType.left if hand_label == "Left" else HandType.right
    config_path = get_default_config_path(
        RobotName[embodiment.dex_robot_name],
        RetargetingType[embodiment.dex_retargeting_type],
        hand,
    )
    logger.info(
        "Building dex-retargeting for %s hand with config %s",
        hand_label,
        config_path,
    )
    return RetargetingConfig.load_from_file(Path(config_path)).build()


def _store_missing(
    qpos: np.ndarray,
    valid: np.ndarray,
    last_qpos: list[np.ndarray],
    has_last: list[bool],
    frame_idx: int,
    slot: int,
    policy: str,
) -> None:
    valid[frame_idx, slot] = False
    if policy == "nan":
        qpos[frame_idx, slot] = np.nan
        return
    if has_last[slot]:
        qpos[frame_idx, slot] = last_qpos[slot]
    else:
        qpos[frame_idx, slot] = 0.0


def _normalize_base_positions(base_pos: np.ndarray, base_valid: np.ndarray, scale: float) -> None:
    """Center each hand trajectory near the default anchors and apply scale."""
    for slot in range(base_pos.shape[1]):
        valid_idx = np.where(base_valid[:, slot])[0]
        if valid_idx.size == 0:
            continue
        first = valid_idx[0]
        origin = base_pos[first, slot].copy()
        base_pos[:, slot, :] = (base_pos[:, slot, :] - origin) * float(scale)
        base_pos[:, slot, :] += DEFAULT_BASE_POS[slot]


def _fill_base_pose_gaps(
    pos: np.ndarray,
    quat: np.ndarray,
    valid: np.ndarray,
    *,
    max_gap: int,
    hold_after_gap: bool,
    default_pos: np.ndarray,
) -> dict[str, int]:
    """Interpolate short invalid runs and hold on long runs."""
    interpolated = 0
    held = 0
    valid_idx = np.where(valid)[0]
    if valid_idx.size == 0:
        pos[:] = default_pos
        quat[:] = IDENTITY_QUAT
        return {"interpolated": 0, "held": int(pos.shape[0])}

    for i in range(len(valid_idx) - 1):
        start = int(valid_idx[i])
        end = int(valid_idx[i + 1])
        gap = end - start - 1
        if gap <= 0 or gap > max_gap:
            continue
        for k in range(1, gap + 1):
            alpha = k / (gap + 1)
            t = start + k
            pos[t] = (1.0 - alpha) * pos[start] + alpha * pos[end]
            quat[t] = _nlerp_quat(quat[start], quat[end], alpha)
            valid[t] = True
            interpolated += 1

    if hold_after_gap:
        first = int(valid_idx[0])
        if first > 0:
            pos[:first] = pos[first]
            quat[:first] = quat[first]
            held += first
            valid[:first] = True
        last_pose_pos = pos[first].copy()
        last_pose_quat = quat[first].copy()
        for t in range(first + 1, pos.shape[0]):
            if valid[t]:
                last_pose_pos = pos[t].copy()
                last_pose_quat = quat[t].copy()
                continue
            pos[t] = last_pose_pos
            quat[t] = last_pose_quat
            valid[t] = True
            held += 1
    return {"interpolated": interpolated, "held": held}


def _nlerp_quat(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Normalized linear quaternion interpolation (wxyz)."""
    a = np.asarray(q0, dtype=np.float32)
    b = np.asarray(q1, dtype=np.float32)
    if float(np.dot(a, b)) < 0.0:
        b = -b
    q = (1.0 - alpha) * a + alpha * b
    norm = float(np.linalg.norm(q))
    if norm <= 1e-8:
        return IDENTITY_QUAT.copy()
    return (q / norm).astype(np.float32)
