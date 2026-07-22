"""Tests for video probing, timestamps, and MP4 encoding."""

from __future__ import annotations

import numpy as np
import pytest
from tests.helpers import write_test_video

from hand_retarget.video.io import (
    VideoReadError,
    iter_frames_bgr,
    iter_frames_rgb,
    probe_video,
    timestamp_ms_for_index,
    write_video,
)


def test_timestamp_ms_is_monotonic_and_correct():
    fps = 30.0
    ts = [timestamp_ms_for_index(i, fps) for i in range(5)]
    assert ts == [0, 33, 67, 100, 133]
    assert all(b > a for a, b in zip(ts, ts[1:], strict=False))


def test_timestamp_handles_nonpositive_fps():
    # Falls back to a default fps instead of dividing by zero.
    assert timestamp_ms_for_index(1, 0.0) > 0


def test_probe_video_reports_properties(tmp_path):
    path = write_test_video(tmp_path / "clip.mp4", num_frames=6, width=64, height=48, fps=30.0)
    info = probe_video(path)
    assert info.width == 64
    assert info.height == 48
    assert info.frame_count == 6
    assert info.fps > 0
    assert info.has_audio is False


def test_probe_missing_file_raises():
    with pytest.raises(VideoReadError):
        probe_video("/nonexistent/does_not_exist.mp4")


def test_probe_invalid_file_raises(tmp_path):
    bad = tmp_path / "not_a_video.mp4"
    bad.write_bytes(b"this is not a video")
    with pytest.raises(VideoReadError):
        probe_video(bad)


def test_iter_frames_rgb_matches_frame_count(tmp_path):
    path = write_test_video(tmp_path / "clip.mp4", num_frames=6)
    frames = list(iter_frames_rgb(path))
    assert len(frames) == 6
    assert frames[0].shape[2] == 3
    assert frames[0].dtype == np.uint8


def test_write_video_produces_playable_file(tmp_path):
    src = write_test_video(tmp_path / "src.mp4", num_frames=5, width=64, height=48)
    frames = list(iter_frames_bgr(src))
    out = write_video(frames, tmp_path / "out.mp4", fps=30.0, rgb=False)
    assert out.is_file()
    assert out.stat().st_size > 0
    # Re-probe the encoded output to confirm it is decodable.
    info = probe_video(out)
    assert info.frame_count == 5
