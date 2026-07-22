"""Video decoding, timestamp helpers, and browser-playable MP4 encoding."""

from __future__ import annotations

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

__all__ = [
    "VideoInfo",
    "VideoWriteError",
    "iter_frames_bgr",
    "iter_frames_rgb",
    "mux_audio",
    "probe_video",
    "timestamp_ms_for_index",
    "write_video",
]
