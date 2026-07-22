"""Pipeline smoke test with a mocked MediaPipe detector (no model download)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from tests.helpers import write_test_video

import hand_retarget.pipeline as pipeline_mod
from hand_retarget.pose.artifact import LandmarkArtifact, empty_frame_arrays
from hand_retarget.retarget.artifact import RetargetArtifact


def _fake_run_landmarker(frames_rgb, timestamps_ms, **kwargs):
    """Stand-in for run_landmarker: consumes frames, fabricates detections."""
    frames = list(frames_rgb)
    num = len(timestamps_ms)
    assert len(frames) == num, "pipeline must feed one frame per timestamp"

    arrays = empty_frame_arrays(num)
    arrays["timestamps_ms"] = np.asarray(timestamps_ms, dtype=np.int64)
    for i in range(num):
        if i % 2 == 0:  # detect on even frames only
            arrays["detected"][i, 1] = True
            arrays["image_landmarks"][i, 1] = np.full(
                (21, 3), 0.5, dtype=np.float32
            )
            arrays["world_landmarks"][i, 1] = np.zeros(
                (21, 3), dtype=np.float32
            )
            arrays["handedness"][i, 1] = "Right"
            arrays["handedness_score"][i, 1] = np.float32(0.9)
    return LandmarkArtifact(metadata=dict(kwargs.get("metadata") or {}), **arrays)


def test_pipeline_end_to_end(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline_mod, "run_landmarker", _fake_run_landmarker)

    src = write_test_video(tmp_path / "src.mp4", num_frames=6, width=64, height=48, fps=30.0)
    out_dir = tmp_path / "job"

    events: list[tuple[float, str]] = []
    result = pipeline_mod.run_pipeline(
        src,
        out_dir,
        run_retarget_stage=False,
        run_sim_stage=False,
        progress=lambda f, m: events.append((f, m)),
    )

    # Artifacts exist and are aligned to the source frame count.
    assert result.annotated_video.is_file()
    assert result.landmarks_npz.is_file()
    assert result.metadata_json.is_file()
    assert result.retargeted_video is None
    assert result.retarget_npz is None
    assert result.retarget_metadata_json is None
    assert result.num_frames == 6
    assert result.num_detected == 3

    # The annotated video is decodable and has the same frame count.
    reloaded = LandmarkArtifact.load(out_dir)
    assert reloaded.num_frames == 6

    # Progress was reported and reached completion.
    assert events
    assert events[-1][0] == 1.0


def test_pipeline_with_mocked_retarget_and_sim(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline_mod, "run_landmarker", _fake_run_landmarker)
    captured_config = {}

    def _fake_run_retarget(artifact, config=None, progress=None):
        captured_config["value"] = config
        t = artifact.num_frames
        qpos = np.zeros((t, 2, 4), dtype=np.float32)
        valid = np.ones((t, 2), dtype=bool)
        if progress:
            progress(1.0, "retarget done")
        return RetargetArtifact(
            timestamps_ms=artifact.timestamps_ms,
            qpos=qpos,
            valid=valid,
            joint_names={"Left": ["j1", "j2", "j3", "j4"], "Right": ["j1", "j2", "j3", "j4"]},
            metadata={},
        )

    def _fake_render(trajectory, output_path, *, fps, **kwargs):
        del trajectory, fps, kwargs
        out = tmp_path / "fake_sim.mp4"
        out.write_bytes(b"fake")
        return out

    monkeypatch.setattr(pipeline_mod, "run_retarget", _fake_run_retarget)
    monkeypatch.setattr(pipeline_mod, "render_bimanual", _fake_render)

    src = write_test_video(tmp_path / "src.mp4", num_frames=4, width=64, height=48, fps=30.0)
    out_dir = tmp_path / "job"

    result = pipeline_mod.run_pipeline(
        src,
        out_dir,
        embodiment="leap",
        run_retarget_stage=True,
        run_sim_stage=True,
        fix_forearms_in_place=False,
    )

    assert result.annotated_video.is_file()
    assert result.landmarks_npz.is_file()
    assert result.retarget_npz and result.retarget_npz.is_file()
    assert result.retarget_metadata_json and result.retarget_metadata_json.is_file()
    assert result.retargeted_video and result.retargeted_video.is_file()
    assert captured_config["value"].fix_forearms_in_place is False
    assert captured_config["value"].embodiment == "leap"


def test_run_retarget_from_landmarks_skips_pose_stage(monkeypatch, tmp_path):
    src = write_test_video(tmp_path / "src.mp4", num_frames=4, width=64, height=48, fps=30.0)
    job_dir = tmp_path / "job"
    monkeypatch.setattr(pipeline_mod, "run_landmarker", _fake_run_landmarker)
    pipeline_mod.run_pipeline(
        src,
        job_dir,
        run_retarget_stage=False,
        run_sim_stage=False,
    )

    captured = {}

    def _fake_run_retarget(artifact, config=None, progress=None):
        captured["frames"] = artifact.num_frames
        captured["embodiment"] = config.embodiment if config else None
        t = artifact.num_frames
        return RetargetArtifact(
            timestamps_ms=artifact.timestamps_ms,
            qpos=np.zeros((t, 2, 2), dtype=np.float32),
            valid=np.ones((t, 2), dtype=bool),
            joint_names={"Left": ["j1", "j2"], "Right": ["j1", "j2"]},
            metadata={"embodiment": config.embodiment if config else "shadow"},
        )

    def _fake_render(trajectory, output_path, *, embodiment, fps, **kwargs):
        del trajectory, embodiment, fps, kwargs
        out = Path(output_path)
        out.write_bytes(b"fake")
        return out

    monkeypatch.setattr(pipeline_mod, "run_retarget", _fake_run_retarget)
    monkeypatch.setattr(pipeline_mod, "render_bimanual", _fake_render)

    rerun_dir = tmp_path / "rerun"
    result = pipeline_mod.run_retarget_from_landmarks(
        job_dir,
        rerun_dir,
        embodiment="allegro",
    )

    assert captured["frames"] == 4
    assert captured["embodiment"] == "allegro"
    assert result.annotated_video is None
    assert result.info is None
    assert result.retarget_npz and result.retarget_npz.is_file()
    assert result.retarget_metadata_json and result.retarget_metadata_json.is_file()
    assert result.retargeted_video and result.retargeted_video.is_file()
    assert result.retarget_artifact.metadata["embodiment"] == "allegro"
