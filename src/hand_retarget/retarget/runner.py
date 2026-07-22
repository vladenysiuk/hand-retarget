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
from hand_retarget.retarget.base_motion import (
    BaseMotionSettings,
    BaseReference,
    WristRotationSettings,
    estimate_base_position,
    mount_wrist_trajectory,
    reference_from_hand_image,
    relative_wrist_trajectory,
    shadow_wrist_joint_angles,
    stabilize_base_trajectory,
)
from hand_retarget.retarget.dex_adapter import (
    build_ref_value,
    world_landmarks_to_mano,
    wrist_base_pose_from_world,
)
from hand_retarget.retarget.embodiment import get_embodiment
from hand_retarget.sim.assets import resolve_dex_urdf_dir

DEFAULT_BASE_POS = np.array([[-0.12, 0.0, 0.0], [0.12, 0.0, 0.0]], dtype=np.float32)
CAMERA_FACING_MOUNT_QUAT = np.array(
    [np.sqrt(0.5), 0.0, 0.0, -np.sqrt(0.5)],
    dtype=np.float32,
)


class RetargetRuntimeError(RuntimeError):
    """Raised when retargeting cannot run due to missing deps/config/assets."""


@dataclass(frozen=True)
class RetargetConfig:
    embodiment: str = "shadow"
    missing_policy: str = "hold"
    download_assets: bool = True
    fix_forearms_in_place: bool = True
    wrist_smoothing_window: int = 7
    wrist_outlier_z_score: float = 5.0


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
    if len(left_joint_names) != len(right_joint_names):
        raise RetargetRuntimeError("Left/right retargeters exposed different DOF counts.")
    joint_names = left_joint_names
    dof = len(joint_names)
    wrist_indices = [
        joint_names.index(name)
        for name in embodiment.wrist_joint_names
        if name in joint_names
    ]
    has_internal_wrist = (
        len(wrist_indices) == len(embodiment.wrist_joint_names)
        and len(wrist_indices) > 0
    )

    qpos = np.zeros((num_frames, len(HAND_LABELS), dof), dtype=np.float32)
    valid = np.zeros((num_frames, len(HAND_LABELS)), dtype=bool)
    last_qpos = [np.zeros(dof, dtype=np.float32), np.zeros(dof, dtype=np.float32)]
    has_last = [False, False]
    if cfg.fix_forearms_in_place:
        base_pos = np.broadcast_to(
            DEFAULT_BASE_POS[None, :, :],
            (num_frames, len(HAND_LABELS), 3),
        ).copy()
    else:
        base_pos = np.full(
            (num_frames, len(HAND_LABELS), 3),
            np.nan,
            dtype=np.float32,
        )
    if cfg.fix_forearms_in_place:
        base_quat = np.tile(
            CAMERA_FACING_MOUNT_QUAT,
            (num_frames, len(HAND_LABELS), 1),
        )
    else:
        base_quat = np.full(
            (num_frames, len(HAND_LABELS), 4),
            np.nan,
            dtype=np.float32,
        )
    base_valid = np.ones((num_frames, len(HAND_LABELS)), dtype=bool)
    raw_position_valid = np.zeros((num_frames, len(HAND_LABELS)), dtype=bool)
    base_references: list[BaseReference | None] = [None, None]
    base_settings = BaseMotionSettings()
    raw_wrist_quat = np.full(
        (num_frames, len(HAND_LABELS), 4),
        np.nan,
        dtype=np.float32,
    )
    raw_wrist_valid = np.zeros((num_frames, len(HAND_LABELS)), dtype=bool)
    wrist_settings = WristRotationSettings(
        smoothing_window=cfg.wrist_smoothing_window,
        outlier_z_score=cfg.wrist_outlier_z_score,
    )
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

            if not cfg.fix_forearms_in_place:
                try:
                    image = landmark_artifact.image_landmarks[t, slot]
                    if base_references[slot] is None:
                        base_references[slot] = reference_from_hand_image(image)
                    base_pos[t, slot] = estimate_base_position(
                        image,
                        base_references[slot],
                        DEFAULT_BASE_POS[slot],
                        settings=base_settings,
                    )
                    raw_position_valid[t, slot] = True
                except ValueError:
                    raw_position_valid[t, slot] = False

            world = landmark_artifact.world_landmarks[t, slot]
            if np.isnan(world).any():
                missing_nan[slot] += 1
                _store_missing(qpos, valid, last_qpos, has_last, t, slot, cfg.missing_policy)
                continue
            try:
                _, wrist_quat = wrist_base_pose_from_world(world, hand_label)
                raw_wrist_quat[t, slot] = wrist_quat
                raw_wrist_valid[t, slot] = True
            except (ValueError, np.linalg.LinAlgError):
                raw_wrist_valid[t, slot] = False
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

    position_diagnostics: dict[str, float | int] = {}
    if not cfg.fix_forearms_in_place:
        for slot, hand_label in enumerate(HAND_LABELS):
            raw_indices = np.flatnonzero(raw_position_valid[:, slot])
            if raw_indices.size == 0:
                base_pos[:, slot] = DEFAULT_BASE_POS[slot]
                diagnostics: dict[str, float | int] = {
                    "base_position_outlier_frames": 0,
                    "base_position_interpolated_frames": num_frames,
                    "raw_position_jerk": 0.0,
                    "filtered_position_jerk": 0.0,
                }
            else:
                filtered_position, diagnostics = stabilize_base_trajectory(
                    base_pos[:, slot],
                    raw_position_valid[:, slot],
                    landmark_artifact.timestamps_ms,
                    settings=base_settings,
                )
                first = int(raw_indices[0])
                filtered_position += DEFAULT_BASE_POS[slot] - filtered_position[first]
                base_pos[:, slot] = filtered_position
            position_diagnostics.update(
                {f"{hand_label.lower()}_{key}": value for key, value in diagnostics.items()}
            )

    wrist_diagnostics: dict[str, float | int] = {}
    for slot, hand_label in enumerate(HAND_LABELS):
        if cfg.fix_forearms_in_place and has_internal_wrist:
            relative_quat, diagnostics = relative_wrist_trajectory(
                raw_wrist_quat[:, slot],
                raw_wrist_valid[:, slot],
                settings=wrist_settings,
            )
            wrist_angles, clipping = shadow_wrist_joint_angles(relative_quat)
            for angle_idx, joint_idx in enumerate(wrist_indices):
                qpos[:, slot, joint_idx] = wrist_angles[:, angle_idx]
            diagnostics.update(clipping)
        elif cfg.fix_forearms_in_place:
            diagnostics = {}
        else:
            base_quat[:, slot], diagnostics = mount_wrist_trajectory(
                raw_wrist_quat[:, slot],
                raw_wrist_valid[:, slot],
                CAMERA_FACING_MOUNT_QUAT,
                settings=wrist_settings,
            )
            for joint_idx in wrist_indices:
                qpos[:, slot, joint_idx] = 0.0
        wrist_diagnostics.update(
            {f"{hand_label.lower()}_{key}": value for key, value in diagnostics.items()}
        )

    if cfg.fix_forearms_in_place and has_internal_wrist:
        wrist_rotation_mode = "first-reliable-relative"
        wrist_rotation_target = "internal-joints"
    elif cfg.fix_forearms_in_place:
        wrist_rotation_mode = "none"
        wrist_rotation_target = "none"
    else:
        wrist_rotation_mode = "first-reliable-relative"
        wrist_rotation_target = "carrier"

    metadata = {
        "embodiment": embodiment.name,
        "missing_policy": cfg.missing_policy,
        "num_frames": num_frames,
        "left_valid_frames": int(np.count_nonzero(valid[:, 0])),
        "right_valid_frames": int(np.count_nonzero(valid[:, 1])),
        "base_position_mode": "fixed" if cfg.fix_forearms_in_place else "tracked",
        "camera_facing_mount_quat_wxyz": CAMERA_FACING_MOUNT_QUAT.tolist(),
        "wrist_rotation_mode": wrist_rotation_mode,
        "wrist_rotation_target": wrist_rotation_target,
        "wrist_rotation_smoothing_window": cfg.wrist_smoothing_window,
        "wrist_rotation_outlier_z_score": cfg.wrist_outlier_z_score,
        "left_base_valid_frames": num_frames,
        "right_base_valid_frames": num_frames,
        "left_raw_wrist_valid_frames": int(np.count_nonzero(raw_wrist_valid[:, 0])),
        "right_raw_wrist_valid_frames": int(np.count_nonzero(raw_wrist_valid[:, 1])),
        **wrist_diagnostics,
    }
    if cfg.fix_forearms_in_place:
        metadata["fixed_base_positions"] = DEFAULT_BASE_POS.tolist()
        if has_internal_wrist:
            metadata["wrist_rotation_joint_names"] = list(embodiment.wrist_joint_names)
    else:
        metadata.update(
            {
                "base_position_smoothing_window": base_settings.smoothing_window,
                "base_position_image_xy_scale": base_settings.image_xy_scale,
                "base_position_depth_scale": base_settings.depth_scale,
                "left_raw_base_position_valid_frames": int(
                    np.count_nonzero(raw_position_valid[:, 0])
                ),
                "right_raw_base_position_valid_frames": int(
                    np.count_nonzero(raw_position_valid[:, 1])
                ),
                **position_diagnostics,
            }
        )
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
    logger.info(
        "Carrier mode=%s: left_wrist_raw=%d right_wrist_raw=%d",
        metadata["base_position_mode"],
        metadata["left_raw_wrist_valid_frames"],
        metadata["right_raw_wrist_valid_frames"],
    )
    return RetargetArtifact(
        timestamps_ms=landmark_artifact.timestamps_ms,
        qpos=qpos,
        valid=valid,
        base_pos=base_pos,
        base_quat=base_quat,
        base_valid=base_valid,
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
