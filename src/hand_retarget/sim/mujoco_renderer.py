"""MuJoCo rendering of bilateral retargeted hand trajectories."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from hand_retarget.retarget.artifact import RetargetArtifact
from hand_retarget.retarget.embodiment import get_embodiment
from hand_retarget.sim.assets import resolve_mujoco_xml
from hand_retarget.video.io import write_video

ProgressFn = Callable[[float, str], None]
logger = logging.getLogger(__name__)


class SimRuntimeError(RuntimeError):
    """Raised when MuJoCo simulation/rendering cannot run."""


def render_bimanual(
    trajectory: RetargetArtifact,
    output_path: str | Path,
    *,
    embodiment: str = "shadow",
    fps: float,
    width: int = 960,
    height: int = 720,
    download_assets: bool = True,
    progress: ProgressFn | None = None,
) -> Path:
    """Render a two-hand clip from a frame-aligned trajectory."""
    try:
        import mujoco
    except ImportError as exc:
        raise SimRuntimeError(
            "MuJoCo is not installed. Install optional deps with `pip install -e \".[sim]\"`."
        ) from exc

    def report(frac: float, msg: str) -> None:
        if progress is not None:
            progress(max(0.0, min(1.0, frac)), msg)

    logger.info(
        "MuJoCo render start: embodiment=%s frames=%d fps=%.2f size=%dx%d",
        embodiment,
        trajectory.num_frames,
        fps,
        width,
        height,
    )
    report(0.0, "Loading MuJoCo models")
    model, left_addrs, right_addrs, carrier_ids = _build_bimanual_model_and_mappings(
        mujoco,
        trajectory,
        embodiment=embodiment,
        download_assets=download_assets,
    )
    logger.info(
        "MuJoCo model ready: nq=%d left_joints=%d right_joints=%d",
        model.nq,
        len(left_addrs),
        len(right_addrs),
    )
    width, height = _clamp_render_size_to_framebuffer(model, width, height)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=height, width=width)
    base_pos, base_quat = _resolve_base_poses(model, trajectory, carrier_ids)
    try:
        frames = _iter_rgb_frames(
            mujoco,
            renderer,
            model,
            data,
            trajectory,
            left_addrs,
            right_addrs,
            carrier_ids,
            base_pos,
            base_quat,
            report,
        )
        out = write_video(
            frames,
            output_path,
            fps=fps,
            rgb=True,
        )
    finally:
        renderer.close()
    logger.info("MuJoCo render done: output=%s", out)
    report(1.0, "MuJoCo render complete")
    return out


def render_bimanual_shadow(
    trajectory: RetargetArtifact,
    output_path: str | Path,
    *,
    fps: float,
    width: int = 960,
    height: int = 720,
    download_assets: bool = True,
    progress: ProgressFn | None = None,
) -> Path:
    """Backward-compatible alias for Shadow Hand rendering."""
    return render_bimanual(
        trajectory,
        output_path,
        embodiment="shadow",
        fps=fps,
        width=width,
        height=height,
        download_assets=download_assets,
        progress=progress,
    )


def _clamp_render_size_to_framebuffer(model, width: int, height: int) -> tuple[int, int]:
    """Clamp requested render size to model offscreen framebuffer limits."""
    vis = getattr(model, "vis", None)
    global_vis = getattr(vis, "global_", None) if vis is not None else None
    if global_vis is None and vis is not None:
        global_vis = getattr(vis, "global", None)

    offwidth = int(getattr(global_vis, "offwidth", 0) or 0) if global_vis is not None else 0
    offheight = int(getattr(global_vis, "offheight", 0) or 0) if global_vis is not None else 0

    out_w = min(width, offwidth) if offwidth > 0 else width
    out_h = min(height, offheight) if offheight > 0 else height
    if out_w != width or out_h != height:
        logger.warning(
            "Requested render size %dx%d exceeds framebuffer %dx%d; clamping to %dx%d. "
            "Increase <visual><global offwidth/offheight> in the model XML to render larger.",
            width,
            height,
            offwidth,
            offheight,
            out_w,
            out_h,
        )
    return out_w, out_h


def _build_bimanual_model_and_mappings(
    mujoco,
    trajectory: RetargetArtifact,
    *,
    embodiment: str,
    download_assets: bool,
):
    left_xml = resolve_mujoco_xml(embodiment, "Left", download=download_assets)
    right_xml = resolve_mujoco_xml(embodiment, "Right", download=download_assets)
    logger.info("Using MuJoCo XMLs: left=%s right=%s", left_xml, right_xml)

    parent = mujoco.MjSpec()
    parent.modelname = f"bimanual_{embodiment}"
    left_carrier = parent.worldbody.add_body(name="left_carrier", pos=[-0.12, 0.0, 0.0])
    right_carrier = parent.worldbody.add_body(name="right_carrier", pos=[0.12, 0.0, 0.0])
    left_site = left_carrier.add_site(name="left_anchor", pos=[0.0, 0.0, 0.0])
    right_site = right_carrier.add_site(name="right_anchor", pos=[0.0, 0.0, 0.0])

    left_spec = mujoco.MjSpec.from_file(str(left_xml))
    right_spec = mujoco.MjSpec.from_file(str(right_xml))
    parent.copy_during_attach = True
    parent.attach(left_spec, site=left_site, prefix="left-")
    parent.attach(right_spec, site=right_site, prefix="right-")
    model = parent.compile()

    spec = get_embodiment(embodiment)
    mujoco_names = list(spec.mujoco_joint_names) if spec.mujoco_joint_names else None
    left_names = trajectory.joint_names.get("Left", [])
    right_names = trajectory.joint_names.get("Right", [])
    if mujoco_names:
        if len(mujoco_names) not in {len(left_names), len(right_names)}:
            raise SimRuntimeError(
                f"Embodiment '{embodiment}' expects {len(mujoco_names)} MuJoCo joints, "
                f"got Left={len(left_names)} Right={len(right_names)}."
            )
    left_addrs = _joint_qpos_addrs(
        mujoco,
        model,
        left_names,
        mujoco_joint_names=mujoco_names,
        side_prefix="left-",
        side="Left",
    )
    right_addrs = _joint_qpos_addrs(
        mujoco,
        model,
        right_names,
        mujoco_joint_names=mujoco_names,
        side_prefix="right-",
        side="Right",
    )
    left_carrier_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_carrier"))
    right_carrier_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_carrier"))
    if left_carrier_id < 0 or right_carrier_id < 0:
        raise SimRuntimeError("Could not resolve carrier bodies for base motion.")
    return model, left_addrs, right_addrs, (left_carrier_id, right_carrier_id)


def _joint_qpos_addrs(
    mujoco,
    model,
    joint_names: list[str],
    *,
    mujoco_joint_names: list[str] | None,
    side_prefix: str,
    side: str,
) -> list[int]:
    addrs: list[int] = []
    missing: list[str] = []
    for index, dex_name in enumerate(joint_names):
        lookup_name = (
            mujoco_joint_names[index]
            if mujoco_joint_names is not None
            else dex_name
        )
        raw_candidates = _joint_name_candidates(lookup_name, side)
        candidates = [f"{side_prefix}{candidate}" for candidate in raw_candidates]
        jid = -1
        for candidate in candidates:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, candidate)
            if jid >= 0:
                break
        if jid < 0:
            missing.append(f"{dex_name}->{lookup_name}")
            continue
        addrs.append(int(model.jnt_qposadr[jid]))
    if missing:
        preview = ", ".join(missing[:5])
        raise SimRuntimeError(f"Could not map {side} joints into MuJoCo model: {preview}")
    return addrs


def _normalize_side_prefix(name: str, side: str) -> str:
    if side == "Left":
        return name.replace("rh_", "lh_")
    return name.replace("lh_", "rh_")


def _joint_name_candidates(name: str, side: str) -> list[str]:
    """Return candidate joint names for side-specific Shadow Hand models."""
    side_tag = "lh_" if side == "Left" else "rh_"
    base = _normalize_side_prefix(name, side)
    candidates = [base]

    if not base.startswith(("lh_", "rh_")):
        candidates.append(f"{side_tag}{base}")
    return candidates


def _iter_rgb_frames(
    mujoco,
    renderer,
    model,
    data,
    trajectory: RetargetArtifact,
    left_addrs: list[int],
    right_addrs: list[int],
    carrier_ids: tuple[int, int],
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    report: ProgressFn | None,
) -> Iterator[np.ndarray]:
    t_total = trajectory.num_frames
    log_every = max(1, t_total // 10)
    left_carrier_id, right_carrier_id = carrier_ids
    for t in range(t_total):
        model.body_pos[left_carrier_id] = base_pos[t, 0]
        model.body_quat[left_carrier_id] = base_quat[t, 0]
        model.body_pos[right_carrier_id] = base_pos[t, 1]
        model.body_quat[right_carrier_id] = base_quat[t, 1]

        left_q = trajectory.qpos[t, 0]
        right_q = trajectory.qpos[t, 1]
        for i, addr in enumerate(left_addrs):
            data.qpos[addr] = float(left_q[i])
        for i, addr in enumerate(right_addrs):
            data.qpos[addr] = float(right_q[i])

        mujoco.mj_forward(model, data)
        renderer.update_scene(data)
        frame = renderer.render()
        if (t + 1) % log_every == 0 or t == t_total - 1:
            logger.info("MuJoCo render progress: %d/%d frames", t + 1, t_total)
        if report is not None and ((t + 1) % 20 == 0 or t == t_total - 1):
            report((t + 1) / max(1, t_total), f"Rendering MuJoCo frame {t + 1}/{t_total}")
        yield frame


def _resolve_base_poses(
    model,
    trajectory: RetargetArtifact,
    carrier_ids: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve per-frame carrier body poses from artifact or static defaults."""
    t = trajectory.num_frames
    base_pos = np.zeros((t, 2, 3), dtype=np.float32)
    base_quat = np.zeros((t, 2, 4), dtype=np.float32)
    left_id, right_id = carrier_ids
    default_pos = np.array([model.body_pos[left_id], model.body_pos[right_id]], dtype=np.float32)
    default_quat = np.array([model.body_quat[left_id], model.body_quat[right_id]], dtype=np.float32)

    if trajectory.base_pos is None or trajectory.base_quat is None:
        base_pos[:] = default_pos
        base_quat[:] = default_quat
        return base_pos, base_quat

    pos = np.asarray(trajectory.base_pos, dtype=np.float32)
    quat = np.asarray(trajectory.base_quat, dtype=np.float32)
    if pos.shape != (t, 2, 3) or quat.shape != (t, 2, 4):
        raise SimRuntimeError(
            "Invalid base pose shapes: "
            f"pos={pos.shape}, quat={quat.shape}, expected ({t},2,3)/({t},2,4)."
        )
    base_pos[:] = pos
    base_quat[:] = quat
    return base_pos, base_quat
