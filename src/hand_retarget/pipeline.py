"""Orchestrate: upload -> detect landmarks -> save artifact -> annotate -> encode."""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from hand_retarget.pose.artifact import LandmarkArtifact
from hand_retarget.pose.mediapipe_landmarker import run_landmarker
from hand_retarget.retarget.artifact import RetargetArtifact
from hand_retarget.retarget.runner import RetargetConfig, run_retarget
from hand_retarget.sim.mujoco_renderer import render_bimanual_shadow
from hand_retarget.video.io import (
    VideoInfo,
    VideoWriteError,
    iter_frames_bgr,
    iter_frames_rgb,
    mux_audio,
    probe_video,
    timestamp_ms_for_index,
    write_video,
)
from hand_retarget.visualization.hand_overlay import iter_annotated_frames

# progress(fraction in [0,1], human-readable stage message)
ProgressFn = Callable[[float, str], None]
logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Paths and stats produced by a pipeline run."""

    annotated_video: Path
    retargeted_video: Path | None
    landmarks_npz: Path
    metadata_json: Path
    retarget_npz: Path | None
    retarget_metadata_json: Path | None
    info: VideoInfo
    artifact: LandmarkArtifact
    retarget_artifact: RetargetArtifact | None

    @property
    def num_frames(self) -> int:
        return self.artifact.num_frames

    @property
    def num_detected(self) -> int:
        return self.artifact.num_detected


def run_pipeline(
    input_video: str | Path,
    output_dir: str | Path | None = None,
    *,
    model_path: str | Path | None = None,
    embodiment: str = "shadow",
    run_retarget_stage: bool = True,
    run_sim_stage: bool = True,
    retarget_missing_policy: str = "hold",
    download_stage_assets: bool = True,
    progress: ProgressFn | None = None,
) -> PipelineResult:
    """Run stages 1-2 on ``input_video`` and return the resulting artifacts."""
    input_video = Path(input_video)
    logger.info(
        "Pipeline start: input=%s embodiment=%s retarget=%s sim=%s",
        input_video,
        embodiment,
        run_retarget_stage,
        run_sim_stage,
    )

    def report(fraction: float, message: str) -> None:
        if progress is not None:
            progress(max(0.0, min(1.0, fraction)), message)

    report(0.0, "Inspecting video")
    info = probe_video(input_video)

    if output_dir is None:
        output_dir = Path(tempfile.mkdtemp(prefix="hand_retarget_"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamps = [
        timestamp_ms_for_index(i, info.fps) for i in range(info.frame_count)
    ]

    # --- Stage: pose estimation --------------------------------------------
    report(0.05, "Detecting hand landmarks")

    def detect_progress(done: int, total: int) -> None:
        frac = done / total if total else 1.0
        report(0.05 + 0.60 * frac, f"Detecting hand landmarks ({done}/{total})")

    artifact = run_landmarker(
        iter_frames_rgb(input_video),
        timestamps,
        model_path=model_path,
        metadata={
            "source_filename": input_video.name,
            "fps": info.fps,
            "width": info.width,
            "height": info.height,
        },
        progress=detect_progress,
    )
    logger.info(
        "Pose done: frames=%d detected_frames=%d",
        artifact.num_frames,
        artifact.num_detected,
    )

    report(0.68, "Saving landmark artifact")
    npz_path, json_path = artifact.save(output_dir)
    logger.info("Landmark artifact saved: npz=%s metadata=%s", npz_path, json_path)

    retarget_artifact: RetargetArtifact | None = None
    retarget_npz_path: Path | None = None
    retarget_json_path: Path | None = None
    sim_path: Path | None = None

    if run_retarget_stage:
        report(0.72, "Retargeting to robot joints")

        def retarget_progress(frac: float, msg: str) -> None:
            report(0.72 + 0.12 * frac, msg)

        retarget_artifact = run_retarget(
            artifact,
            config=RetargetConfig(
                embodiment=embodiment,
                missing_policy=retarget_missing_policy,
                download_assets=download_stage_assets,
            ),
            progress=retarget_progress,
        )
        retarget_npz_path, retarget_json_path = retarget_artifact.save(output_dir)
        logger.info(
            "Retarget artifact saved: npz=%s metadata=%s",
            retarget_npz_path,
            retarget_json_path,
        )
        logger.info(
            "Retarget summary: left_valid=%s right_valid=%s "
            "left_base_valid=%s right_base_valid=%s left_base_interp=%s right_base_interp=%s",
            retarget_artifact.metadata.get("left_valid_frames"),
            retarget_artifact.metadata.get("right_valid_frames"),
            retarget_artifact.metadata.get("left_base_valid_frames"),
            retarget_artifact.metadata.get("right_base_valid_frames"),
            retarget_artifact.metadata.get("left_base_interpolated_frames"),
            retarget_artifact.metadata.get("right_base_interpolated_frames"),
        )

        if run_sim_stage:
            report(0.84, "Rendering MuJoCo simulation")

            def sim_progress(frac: float, msg: str) -> None:
                report(0.84 + 0.10 * frac, msg)

            sim_path = render_bimanual_shadow(
                retarget_artifact,
                output_dir / "retargeted.mp4",
                fps=info.fps,
                download_assets=download_stage_assets,
                progress=sim_progress,
            )
            logger.info("MuJoCo render saved: %s", sim_path)

    # --- Stage: visualization + encoding -----------------------------------
    report(0.94, "Rendering landmark overlay")
    video_only = output_dir / "annotated_video_only.mp4"
    write_video(
        iter_annotated_frames(iter_frames_bgr(input_video), artifact),
        video_only,
        fps=info.fps,
        rgb=False,
    )

    annotated_path = output_dir / "annotated.mp4"
    if info.has_audio:
        report(0.98, "Muxing audio")
        try:
            mux_audio(video_only, input_video, annotated_path)
            video_only.unlink(missing_ok=True)
        except VideoWriteError:
            # Audio is best-effort; fall back to the video-only render.
            video_only.replace(annotated_path)
    else:
        video_only.replace(annotated_path)

    report(1.0, "Done")
    logger.info("Pipeline done: output_dir=%s", output_dir)
    return PipelineResult(
        annotated_video=annotated_path,
        retargeted_video=sim_path,
        landmarks_npz=npz_path,
        metadata_json=json_path,
        retarget_npz=retarget_npz_path,
        retarget_metadata_json=retarget_json_path,
        info=info,
        artifact=artifact,
        retarget_artifact=retarget_artifact,
    )
