"""Tests for storing MediaPipe results in stable two-hand slots."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from hand_retarget.pose.artifact import NUM_LANDMARKS, empty_frame_arrays
from hand_retarget.pose.mediapipe_landmarker import _store_result


def _landmarks(x: float):
    return [
        SimpleNamespace(x=x, y=0.5, z=float(index) / NUM_LANDMARKS)
        for index in range(NUM_LANDMARKS)
    ]


def _result(labels: list[str | None], xs: list[float]):
    handedness = []
    for label in labels:
        if label is None:
            handedness.append([])
        else:
            handedness.append(
                [
                    SimpleNamespace(
                        category_name=label,
                        display_name="",
                        score=0.9,
                    )
                ]
            )
    return SimpleNamespace(
        hand_landmarks=[_landmarks(x) for x in xs],
        hand_world_landmarks=[_landmarks(x / 10) for x in xs],
        handedness=handedness,
    )


def test_store_result_assigns_left_and_right_slots_independent_of_result_order():
    arrays = empty_frame_arrays(1)

    _store_result(arrays, 0, _result(["Right", "Left"], [0.8, 0.2]))

    assert np.all(arrays["detected"][0])
    assert arrays["handedness"][0].tolist() == ["Left", "Right"]
    assert arrays["image_landmarks"][0, 0, 0, 0] == np.float32(0.2)
    assert arrays["image_landmarks"][0, 1, 0, 0] == np.float32(0.8)


def test_store_result_leaves_missing_hand_slot_empty():
    arrays = empty_frame_arrays(1)

    _store_result(arrays, 0, _result(["Left"], [0.25]))

    assert arrays["detected"][0].tolist() == [True, False]
    assert arrays["handedness"][0].tolist() == ["Left", ""]
    assert np.isnan(arrays["image_landmarks"][0, 1]).all()


def test_store_result_uses_free_slot_for_duplicate_or_missing_label():
    arrays = empty_frame_arrays(1)

    _store_result(arrays, 0, _result(["Right", "Right"], [0.8, 0.7]))

    assert np.all(arrays["detected"][0])
    assert arrays["handedness"][0].tolist() == ["Left", "Right"]
