"""Gradio UI: upload a video, run hand-landmark detection, preview the overlay."""

from __future__ import annotations

import logging
from pathlib import Path

import gradio as gr

from hand_retarget.pipeline import run_pipeline, run_retarget_from_landmarks
from hand_retarget.retarget.embodiment import embodiment_choices

# Module-level singleton so Gradio injects progress without a call in defaults.
_PROGRESS = gr.Progress()

_LABEL_TO_KEY = dict(embodiment_choices())
_DEFAULT_LABEL = next(iter(_LABEL_TO_KEY))


def _format_retarget_status(result) -> str:
    meta = result.retarget_artifact.metadata if result.retarget_artifact else {}
    embodiment_name = meta.get("embodiment", "unknown")
    lines = [f"Embodiment: {embodiment_name}."]
    if result.retarget_artifact is not None:
        left_valid = int(result.retarget_artifact.valid[:, 0].sum())
        right_valid = int(result.retarget_artifact.valid[:, 1].sum())
        lines.append(f"Retarget valid frames - Left: {left_valid}, Right: {right_valid}.")
        if meta.get("base_position_mode") == "fixed":
            if meta.get("wrist_rotation_target") == "internal-joints":
                lines.append(
                    "Fixed camera-facing mounts; wrist rotation mapped to internal joints - "
                    f"raw wrist frames Left: {meta.get('left_raw_wrist_valid_frames', 0)}, "
                    f"Right: {meta.get('right_raw_wrist_valid_frames', 0)}."
                )
            else:
                lines.append(
                    "Fixed camera-facing mounts; finger motion only (no wrist DOFs) - "
                    f"raw wrist frames Left: {meta.get('left_raw_wrist_valid_frames', 0)}, "
                    f"Right: {meta.get('right_raw_wrist_valid_frames', 0)}."
                )
        elif meta.get("base_position_mode") == "tracked":
            lines.append(
                "Tracked carrier positions; stabilized wrist rotation uses the carrier - "
                f"raw wrist frames Left: {meta.get('left_raw_wrist_valid_frames', 0)}, "
                f"Right: {meta.get('right_raw_wrist_valid_frames', 0)}."
            )
    return "\n".join(lines)


def _process_video(
    video_path: str | None,
    hand_label: str,
    enable_carrier_motion: bool = False,
    progress: gr.Progress = _PROGRESS,
):
    """Gradio callback: run the full pipeline and return outputs for the UI."""
    if not video_path:
        raise gr.Error("Please upload a video first.")

    embodiment = _LABEL_TO_KEY.get(hand_label, "shadow")

    def report(fraction: float, message: str) -> None:
        progress(fraction, desc=message)

    try:
        result = run_pipeline(
            video_path,
            embodiment=embodiment,
            fix_forearms_in_place=not enable_carrier_motion,
            progress=report,
        )
    except Exception as exc:  # noqa: BLE001 - present a friendly UI error
        raise gr.Error(f"Processing failed: {exc}") from exc

    rate = (result.num_detected / result.num_frames) if result.num_frames else 0.0
    status = (
        f"Detected at least one hand in {result.num_detected} / {result.num_frames} frames "
        f"({rate:.0%}).\n"
        f"Resolution: {result.info.width}x{result.info.height} @ {result.info.fps:.2f} fps.\n"
        f"{_format_retarget_status(result)}"
    )
    return (
        str(result.annotated_video),
        str(result.retargeted_video) if result.retargeted_video else None,
        str(result.landmarks_npz),
        str(result.metadata_json),
        str(result.retarget_npz) if result.retarget_npz else None,
        str(result.retarget_metadata_json) if result.retarget_metadata_json else None,
        status,
    )


def _process_landmarks(
    landmarks_path: str | None,
    hand_label: str,
    enable_carrier_motion: bool = False,
    progress: gr.Progress = _PROGRESS,
):
    """Gradio callback: retarget from an existing landmark artifact."""
    if not landmarks_path:
        raise gr.Error("Please upload landmarks.npz or a job directory first.")

    embodiment = _LABEL_TO_KEY.get(hand_label, "shadow")

    def report(fraction: float, message: str) -> None:
        progress(fraction, desc=message)

    try:
        result = run_retarget_from_landmarks(
            landmarks_path,
            embodiment=embodiment,
            fix_forearms_in_place=not enable_carrier_motion,
            progress=report,
        )
    except Exception as exc:  # noqa: BLE001 - present a friendly UI error
        raise gr.Error(f"Retargeting failed: {exc}") from exc

    status = (
        f"Loaded {result.num_frames} frames from {Path(landmarks_path).name}.\n"
        f"{_format_retarget_status(result)}"
    )
    return (
        str(result.retargeted_video) if result.retargeted_video else None,
        str(result.retarget_npz) if result.retarget_npz else None,
        str(result.retarget_metadata_json) if result.retarget_metadata_json else None,
        status,
    )


def _video_component(label: str) -> gr.Video:
    """Build a Video player.

    Both the input and the annotated-preview players are constructed identically
    with ``interactive=True``. The interactive player is the one that plays
    correctly in the browser; a non-interactive (output-only) player renders a
    variant whose manual play button is unresponsive. Forcing ``interactive=True``
    on the preview (even though it is populated as an output) makes it use the
    same working player as the input.
    """
    return gr.Video(label=label, sources=["upload"], format="mp4", interactive=True)


def build_demo() -> gr.Blocks:
    hand_choices = [label for label, _ in embodiment_choices()]

    with gr.Blocks(title="Hand Landmarks") as demo:
        gr.Markdown(
            "# Hand Landmark Extractor\n"
            "Upload footage of hand motion or an existing landmark artifact. "
            "MediaPipe estimates 21 landmarks for up to two hands per frame, "
            "then retargets to a selectable robot hand. Fixed forearm mounts are "
            "used by default; enable carrier motion to track hand position in space."
        )
        with gr.Tabs():
            with gr.Tab("Process video"):
                with gr.Row():
                    with gr.Column():
                        video_in = _video_component("Input video")
                        hand_video = gr.Dropdown(
                            choices=hand_choices,
                            value=_DEFAULT_LABEL,
                            label="Robot hand",
                        )
                        carrier_motion_video = gr.Checkbox(
                            label="Enable carrier motion",
                            value=False,
                            info=(
                                "Track hand position and wrist rotation on moving "
                                "carrier bodies instead of fixed mounts."
                            ),
                        )
                        run_btn = gr.Button("Process video", variant="primary")
                    with gr.Column():
                        video_out = _video_component("Annotated preview")
                        sim_video_out = _video_component("Retargeted MuJoCo preview")
                        status = gr.Textbox(label="Status", lines=4, interactive=False)
                with gr.Row():
                    npz_out = gr.File(label="Landmarks (landmarks.npz)")
                    json_out = gr.File(label="Metadata (metadata.json)")
                    retarget_npz_out = gr.File(label="Retargeted joints (retargeted_joints.npz)")
                    retarget_json_out = gr.File(label="Retarget metadata (retarget_metadata.json)")

                run_btn.click(
                    fn=_process_video,
                    inputs=[video_in, hand_video, carrier_motion_video],
                    outputs=[
                        video_out,
                        sim_video_out,
                        npz_out,
                        json_out,
                        retarget_npz_out,
                        retarget_json_out,
                        status,
                    ],
                )

            with gr.Tab("Retarget from landmarks"):
                with gr.Row():
                    with gr.Column():
                        landmarks_in = gr.File(
                            label="Landmarks (landmarks.npz or job folder)",
                            file_types=[".npz"],
                        )
                        hand_landmarks = gr.Dropdown(
                            choices=hand_choices,
                            value=_DEFAULT_LABEL,
                            label="Robot hand",
                        )
                        carrier_motion_landmarks = gr.Checkbox(
                            label="Enable carrier motion",
                            value=False,
                            info=(
                                "Track hand position and wrist rotation on moving "
                                "carrier bodies instead of fixed mounts."
                            ),
                        )
                        rerun_btn = gr.Button("Retarget", variant="primary")
                    with gr.Column():
                        rerun_sim_out = _video_component("Retargeted MuJoCo preview")
                        rerun_status = gr.Textbox(label="Status", lines=4, interactive=False)
                with gr.Row():
                    rerun_npz_out = gr.File(label="Retargeted joints (retargeted_joints.npz)")
                    rerun_json_out = gr.File(label="Retarget metadata (retarget_metadata.json)")

                rerun_btn.click(
                    fn=_process_landmarks,
                    inputs=[landmarks_in, hand_landmarks, carrier_motion_landmarks],
                    outputs=[
                        rerun_sim_out,
                        rerun_npz_out,
                        rerun_json_out,
                        rerun_status,
                    ],
                )
    return demo


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    build_demo().launch()


if __name__ == "__main__":
    main()
