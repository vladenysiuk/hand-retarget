"""Gradio UI: upload a video, run hand-landmark detection, preview the overlay."""

from __future__ import annotations

import logging

import gradio as gr

from hand_retarget.pipeline import run_pipeline

# Module-level singleton so Gradio injects progress without a call in defaults.
_PROGRESS = gr.Progress()


def _process(video_path: str | None, progress: gr.Progress = _PROGRESS):
    """Gradio callback: run the pipeline and return outputs for the UI."""
    if not video_path:
        raise gr.Error("Please upload a video first.")

    def report(fraction: float, message: str) -> None:
        progress(fraction, desc=message)

    try:
        result = run_pipeline(video_path, progress=report)
    except Exception as exc:  # noqa: BLE001 - present a friendly UI error
        raise gr.Error(f"Processing failed: {exc}") from exc

    rate = (result.num_detected / result.num_frames) if result.num_frames else 0.0
    status = (
        f"Detected at least one hand in {result.num_detected} / {result.num_frames} frames "
        f"({rate:.0%}).\n"
        f"Resolution: {result.info.width}x{result.info.height} @ {result.info.fps:.2f} fps."
    )
    if result.retarget_artifact is not None:
        left_valid = int(result.retarget_artifact.valid[:, 0].sum())
        right_valid = int(result.retarget_artifact.valid[:, 1].sum())
        status += f"\nRetarget valid frames - Left: {left_valid}, Right: {right_valid}."
        meta = result.retarget_artifact.metadata
        if meta.get("base_motion_enabled"):
            status += (
                "\nBase pose valid/interp - "
                f"Left: {meta.get('left_base_valid_frames', 0)}/"
                f"{meta.get('left_base_interpolated_frames', 0)}, "
                f"Right: {meta.get('right_base_valid_frames', 0)}/"
                f"{meta.get('right_base_interpolated_frames', 0)}."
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
    with gr.Blocks(title="Hand Landmarks") as demo:
        gr.Markdown(
            "# Hand Landmark Extractor\n"
            "Upload footage of hand motion. MediaPipe estimates 21 landmarks "
            "for up to two hands per frame (automatic left/right), and the "
            "landmarks are drawn back onto the original video."
        )
        with gr.Row():
            with gr.Column():
                video_in = _video_component("Input video")
                run_btn = gr.Button("Process video", variant="primary")
            with gr.Column():
                video_out = _video_component("Annotated preview")
                sim_video_out = _video_component("Retargeted MuJoCo preview")
                status = gr.Textbox(label="Status", lines=3, interactive=False)
        with gr.Row():
            npz_out = gr.File(label="Landmarks (landmarks.npz)")
            json_out = gr.File(label="Metadata (metadata.json)")
            retarget_npz_out = gr.File(label="Retargeted joints (retargeted_joints.npz)")
            retarget_json_out = gr.File(label="Retarget metadata (retarget_metadata.json)")

        run_btn.click(
            fn=_process,
            inputs=[video_in],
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
    return demo


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    build_demo().launch()


if __name__ == "__main__":
    main()
