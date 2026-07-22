"""Embodiment registry for retarget + simulation backends."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EmbodimentSpec:
    """Retargeting/simulation wiring for one hand embodiment."""

    name: str
    label: str
    dex_robot_name: str
    dex_retargeting_type: str
    mujoco_package: str
    wrist_joint_names: tuple[str, ...]
    dex_left_config_basename: str
    dex_right_config_basename: str
    dex_left_urdf_relpath: str
    dex_right_urdf_relpath: str
    mujoco_left_xml_relpath: str
    mujoco_right_xml_relpath: str
    # MuJoCo joint names in dex-retargeting qpos order; empty uses trajectory names.
    mujoco_joint_names: tuple[str, ...] = ()


EMBODIMENTS: dict[str, EmbodimentSpec] = {
    "shadow": EmbodimentSpec(
        name="shadow",
        label="Shadow Hand",
        dex_robot_name="shadow",
        dex_retargeting_type="dexpilot",
        mujoco_package="shadow_hand",
        wrist_joint_names=("WRJ2", "WRJ1"),
        dex_left_config_basename="shadow_hand_left_dexpilot.yml",
        dex_right_config_basename="shadow_hand_right_dexpilot.yml",
        dex_left_urdf_relpath="robots/hands/shadow_hand/shadow_hand_left.urdf",
        dex_right_urdf_relpath="robots/hands/shadow_hand/shadow_hand_right.urdf",
        mujoco_left_xml_relpath="shadow_hand/left_hand.xml",
        mujoco_right_xml_relpath="shadow_hand/right_hand.xml",
    ),
    "allegro": EmbodimentSpec(
        name="allegro",
        label="Allegro Hand",
        dex_robot_name="allegro",
        dex_retargeting_type="dexpilot",
        mujoco_package="wonik_allegro",
        wrist_joint_names=(),
        dex_left_config_basename="allegro_hand_left_dexpilot.yml",
        dex_right_config_basename="allegro_hand_right_dexpilot.yml",
        dex_left_urdf_relpath="robots/hands/allegro_hand/allegro_hand_left.urdf",
        dex_right_urdf_relpath="robots/hands/allegro_hand/allegro_hand_right.urdf",
        mujoco_left_xml_relpath="wonik_allegro/left_hand.xml",
        mujoco_right_xml_relpath="wonik_allegro/right_hand.xml",
        mujoco_joint_names=(
            "ffj0", "ffj1", "ffj2", "ffj3",
            "thj0", "thj1", "thj2", "thj3",
            "mfj0", "mfj1", "mfj2", "mfj3",
            "rfj0", "rfj1", "rfj2", "rfj3",
        ),
    ),
    "leap": EmbodimentSpec(
        name="leap",
        label="LEAP Hand",
        dex_robot_name="leap",
        dex_retargeting_type="dexpilot",
        mujoco_package="leap_hand",
        wrist_joint_names=(),
        dex_left_config_basename="leap_hand_left_dexpilot.yml",
        dex_right_config_basename="leap_hand_right_dexpilot.yml",
        dex_left_urdf_relpath="robots/hands/leap_hand/leap_hand_left.urdf",
        dex_right_urdf_relpath="robots/hands/leap_hand/leap_hand_right.urdf",
        mujoco_left_xml_relpath="leap_hand/left_hand.xml",
        mujoco_right_xml_relpath="leap_hand/right_hand.xml",
        mujoco_joint_names=(
            "if_mcp", "if_rot", "if_pip", "if_dip",
            "th_cmc", "th_axl", "th_mcp", "th_ipl",
            "mf_mcp", "mf_rot", "mf_pip", "mf_dip",
            "rf_mcp", "rf_rot", "rf_pip", "rf_dip",
        ),
    ),
}


def get_embodiment(name: str) -> EmbodimentSpec:
    """Return a registered embodiment or raise a clear error."""
    try:
        return EMBODIMENTS[name]
    except KeyError as exc:
        known = ", ".join(sorted(EMBODIMENTS))
        raise ValueError(f"Unknown embodiment '{name}'. Available: {known}.") from exc


def list_embodiments() -> list[EmbodimentSpec]:
    """Return all registered embodiments in stable key order."""
    return [EMBODIMENTS[key] for key in sorted(EMBODIMENTS)]


def embodiment_choices() -> list[tuple[str, str]]:
    """Return UI dropdown choices as (label, key) pairs."""
    return [(spec.label, spec.name) for spec in list_embodiments()]
