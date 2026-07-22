"""Video I/O: probing, frame iteration, timestamp helpers, and MP4 encoding."""

from __future__ import annotations

import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np

# Fallback fps used when a container does not report a sane frame rate.
_DEFAULT_FPS = 30.0


class VideoReadError(ValueError):
    """Raised when a video cannot be opened or contains no decodable frames."""


class VideoWriteError(RuntimeError):
    """Raised when encoding or audio muxing fails."""


@dataclass(frozen=True)
class VideoInfo:
    """Basic properties of a source video."""

    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    has_audio: bool


def probe_video(path: str | Path) -> VideoInfo:
    """Open ``path`` and return its :class:`VideoInfo`, validating the input."""
    path = Path(path)
    if not path.is_file():
        raise VideoReadError(f"Video file does not exist: {path}")

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoReadError(f"Could not open video (unsupported/corrupt?): {path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if not np.isfinite(fps) or fps <= 0:
            fps = _DEFAULT_FPS

        # Verify at least one frame is actually decodable.
        ok, _ = cap.read()
        if not ok:
            raise VideoReadError(f"Video contains no decodable frames: {path}")
    finally:
        cap.release()

    frame_count = reported_count if reported_count > 0 else _count_frames(path)
    if frame_count <= 0:
        raise VideoReadError(f"Could not determine a positive frame count: {path}")

    if width <= 0 or height <= 0:
        raise VideoReadError(f"Invalid frame dimensions {width}x{height}: {path}")

    return VideoInfo(
        path=path,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        has_audio=_has_audio_stream(path),
    )


def _count_frames(path: Path) -> int:
    """Count frames by decoding (used when the container omits a frame count)."""
    cap = cv2.VideoCapture(str(path))
    count = 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            count += 1
    finally:
        cap.release()
    return count


def _has_audio_stream(path: Path) -> bool:
    """Best-effort detection of an audio stream via ffprobe (falls back to False)."""
    ffprobe = _ffprobe_exe()
    if ffprobe is None:
        return False
    try:
        result = subprocess.run(
            [
                ffprobe,
                "-v", "error",
                "-select_streams", "a",
                "-show_entries", "stream=index",
                "-of", "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(result.stdout.strip())


def _ffprobe_exe() -> str | None:
    """Locate an ffprobe binary next to the ffmpeg binary, or on PATH."""
    import shutil

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    candidate = Path(ffmpeg).with_name("ffprobe")
    if candidate.is_file():
        return str(candidate)
    return shutil.which("ffprobe")


def timestamp_ms_for_index(index: int, fps: float) -> int:
    """Return a monotonic millisecond timestamp for frame ``index`` at ``fps``."""
    if fps <= 0:
        fps = _DEFAULT_FPS
    return int(round(index * 1000.0 / fps))


def iter_frames_bgr(path: str | Path) -> Iterator[np.ndarray]:
    """Yield decoded frames as BGR uint8 arrays (OpenCV native order)."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoReadError(f"Could not open video: {path}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def iter_frames_rgb(path: str | Path) -> Iterator[np.ndarray]:
    """Yield decoded frames as contiguous RGB uint8 arrays (MediaPipe order)."""
    for frame_bgr in iter_frames_bgr(path):
        yield np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


def write_video(
    frames: Iterable[np.ndarray],
    output_path: str | Path,
    fps: float,
    *,
    rgb: bool = False,
) -> Path:
    """Encode ``frames`` to a browser-playable H.264 MP4 (yuv420p).

    Frames are assumed BGR (OpenCV order) unless ``rgb=True``. Returns the
    output path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if fps <= 0:
        fps = _DEFAULT_FPS

    writer = imageio.get_writer(
        output_path,
        format="FFMPEG",
        mode="I",
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,  # allow arbitrary (odd) frame sizes
        ffmpeg_log_level="error",
        # Move the moov atom to the front so browsers can play the MP4
        # progressively (without faststart, playback fails while seeking works).
        output_params=["-movflags", "+faststart"],
    )
    wrote_any = False
    try:
        for frame in frames:
            rgb_frame = frame if rgb else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            writer.append_data(np.ascontiguousarray(rgb_frame))
            wrote_any = True
    except Exception as exc:  # noqa: BLE001 - surface a clear encoding error
        raise VideoWriteError(f"Failed while encoding video to {output_path}: {exc}") from exc
    finally:
        writer.close()

    if not wrote_any:
        raise VideoWriteError(f"No frames were written to {output_path}.")
    return output_path


def mux_audio(video_path: str | Path, audio_source: str | Path, output_path: str | Path) -> Path:
    """Copy the audio track from ``audio_source`` onto ``video_path`` -> ``output_path``.

    Falls back to returning the video-only file (copied) if muxing fails.
    """
    video_path = Path(video_path)
    audio_source = Path(audio_source)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    cmd = [
        ffmpeg, "-y",
        "-i", str(video_path),
        "-i", str(audio_source),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-movflags", "+faststart",
        "-shortest",
        str(output_path),
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=600, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise VideoWriteError(f"ffmpeg audio muxing failed to start: {exc}") from exc

    if result.returncode != 0 or not output_path.is_file():
        raise VideoWriteError(
            "ffmpeg audio muxing failed:\n" + (result.stderr or "").strip()
        )
    return output_path
