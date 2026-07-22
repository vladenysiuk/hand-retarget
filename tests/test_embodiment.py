"""Tests for the hand embodiment registry."""

from __future__ import annotations

from hand_retarget.retarget.embodiment import (
    embodiment_choices,
    get_embodiment,
    list_embodiments,
)


def test_registry_has_three_hands_with_unique_labels():
    specs = list_embodiments()
    assert [spec.name for spec in specs] == ["allegro", "leap", "shadow"]
    labels = [spec.label for spec in specs]
    assert len(labels) == len(set(labels))


def test_shadow_has_wrist_joints_other_hands_do_not():
    shadow = get_embodiment("shadow")
    allegro = get_embodiment("allegro")
    leap = get_embodiment("leap")
    assert shadow.wrist_joint_names == ("WRJ2", "WRJ1")
    assert allegro.wrist_joint_names == ()
    assert leap.wrist_joint_names == ()
    assert shadow.mujoco_joint_names == ()
    assert len(allegro.mujoco_joint_names) == 16
    assert len(leap.mujoco_joint_names) == 16


def test_embodiment_choices_match_registry():
    choices = embodiment_choices()
    assert len(choices) == 3
    for label, key in choices:
        assert get_embodiment(key).label == label
