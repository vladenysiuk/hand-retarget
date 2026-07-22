"""Tests for GUI hand-selection and pipeline wiring."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

import hand_retarget.app as app


def test_process_video_forwards_selected_embodiment(monkeypatch):
    captured = {}

    def fake_run_pipeline(video_path, *, embodiment, fix_forearms_in_place, progress):
        captured["video_path"] = video_path
        captured["embodiment"] = embodiment
        captured["fix_forearms_in_place"] = fix_forearms_in_place
        progress(0.5, "working")
        retarget = SimpleNamespace(
            valid=np.ones((3, 2), dtype=bool),
            metadata={
                "embodiment": embodiment,
                "base_position_mode": "fixed",
                "wrist_rotation_target": "none",
                "left_raw_wrist_valid_frames": 3,
                "right_raw_wrist_valid_frames": 2,
            },
        )
        return SimpleNamespace(
            num_detected=3,
            num_frames=3,
            info=SimpleNamespace(width=64, height=48, fps=30.0),
            retarget_artifact=retarget,
            annotated_video="annotated.mp4",
            retargeted_video="retargeted.mp4",
            landmarks_npz="landmarks.npz",
            metadata_json="metadata.json",
            retarget_npz="retargeted_joints.npz",
            retarget_metadata_json="retarget_metadata.json",
        )

    monkeypatch.setattr(app, "run_pipeline", fake_run_pipeline)
    updates = []
    result = app._process_video(
        "input.mp4",
        "Allegro Hand",
        enable_carrier_motion=False,
        progress=lambda fraction, desc: updates.append((fraction, desc)),
    )

    assert captured == {
        "video_path": "input.mp4",
        "embodiment": "allegro",
        "fix_forearms_in_place": True,
    }
    assert updates == [(0.5, "working")]
    assert "Embodiment: allegro." in result[-1]
    assert "finger motion only" in result[-1]


def test_process_landmarks_forwards_selected_embodiment(monkeypatch):
    captured = {}

    def fake_run_retarget_from_landmarks(landmarks, *, embodiment, fix_forearms_in_place, progress):
        captured["landmarks"] = landmarks
        captured["embodiment"] = embodiment
        captured["fix_forearms_in_place"] = fix_forearms_in_place
        progress(1.0, "done")
        retarget = SimpleNamespace(
            valid=np.ones((2, 2), dtype=bool),
            metadata={
                "embodiment": embodiment,
                "base_position_mode": "fixed",
                "wrist_rotation_target": "internal-joints",
                "left_raw_wrist_valid_frames": 2,
                "right_raw_wrist_valid_frames": 2,
            },
        )
        return SimpleNamespace(
            num_frames=2,
            retarget_artifact=retarget,
            retargeted_video="retargeted.mp4",
            retarget_npz="retargeted_joints.npz",
            retarget_metadata_json="retarget_metadata.json",
        )

    monkeypatch.setattr(app, "run_retarget_from_landmarks", fake_run_retarget_from_landmarks)
    result = app._process_landmarks(
        "landmarks.npz",
        "Shadow Hand",
        enable_carrier_motion=False,
    )

    assert captured == {
        "landmarks": "landmarks.npz",
        "embodiment": "shadow",
        "fix_forearms_in_place": True,
    }
    assert "Embodiment: shadow." in result[-1]
    assert "internal joints" in result[-1]


def test_process_video_enables_carrier_motion(monkeypatch):
    captured = {}

    def fake_run_pipeline(video_path, *, embodiment, fix_forearms_in_place, progress):
        captured["fix_forearms_in_place"] = fix_forearms_in_place
        progress(1.0, "done")
        retarget = SimpleNamespace(
            valid=np.ones((1, 2), dtype=bool),
            metadata={
                "embodiment": embodiment,
                "base_position_mode": "tracked",
                "wrist_rotation_target": "carrier",
                "left_raw_wrist_valid_frames": 1,
                "right_raw_wrist_valid_frames": 1,
            },
        )
        return SimpleNamespace(
            num_detected=1,
            num_frames=1,
            info=SimpleNamespace(width=64, height=48, fps=30.0),
            retarget_artifact=retarget,
            annotated_video="annotated.mp4",
            retargeted_video="retargeted.mp4",
            landmarks_npz="landmarks.npz",
            metadata_json="metadata.json",
            retarget_npz="retargeted_joints.npz",
            retarget_metadata_json="retarget_metadata.json",
        )

    monkeypatch.setattr(app, "run_pipeline", fake_run_pipeline)
    result = app._process_video("input.mp4", "Shadow Hand", enable_carrier_motion=True)

    assert captured["fix_forearms_in_place"] is False
    assert "Tracked carrier positions" in result[-1]


def test_process_landmarks_enables_carrier_motion(monkeypatch):
    captured = {}

    def fake_run_retarget_from_landmarks(landmarks, *, embodiment, fix_forearms_in_place, progress):
        captured["fix_forearms_in_place"] = fix_forearms_in_place
        progress(1.0, "done")
        retarget = SimpleNamespace(
            valid=np.ones((1, 2), dtype=bool),
            metadata={
                "embodiment": embodiment,
                "base_position_mode": "tracked",
                "wrist_rotation_target": "carrier",
                "left_raw_wrist_valid_frames": 1,
                "right_raw_wrist_valid_frames": 1,
            },
        )
        return SimpleNamespace(
            num_frames=1,
            retarget_artifact=retarget,
            retargeted_video="retargeted.mp4",
            retarget_npz="retargeted_joints.npz",
            retarget_metadata_json="retarget_metadata.json",
        )

    monkeypatch.setattr(app, "run_retarget_from_landmarks", fake_run_retarget_from_landmarks)
    result = app._process_landmarks("landmarks.npz", "Shadow Hand", enable_carrier_motion=True)

    assert captured["fix_forearms_in_place"] is False
    assert "Tracked carrier positions" in result[-1]
