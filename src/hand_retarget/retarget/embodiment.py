"""Embodiment registry for retarget + simulation backends."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EmbodimentSpec:
    """Retargeting/simulation wiring for one hand embodiment."""

    name: str
    dex_robot_name: str
    dex_retargeting_type: str
    dex_left_config_basename: str
    dex_right_config_basename: str
    dex_left_urdf_relpath: str
    dex_right_urdf_relpath: str
    mujoco_left_xml_relpath: str
    mujoco_right_xml_relpath: str


EMBODIMENTS: dict[str, EmbodimentSpec] = {
    "shadow": EmbodimentSpec(
        name="shadow",
        dex_robot_name="shadow",
        dex_retargeting_type="dexpilot",
        dex_left_config_basename="shadow_hand_left_dexpilot.yml",
        dex_right_config_basename="shadow_hand_right_dexpilot.yml",
        dex_left_urdf_relpath="robots/hands/shadow_hand/shadow_hand_left.urdf",
        dex_right_urdf_relpath="robots/hands/shadow_hand/shadow_hand_right.urdf",
        mujoco_left_xml_relpath="shadow_hand/left_hand.xml",
        mujoco_right_xml_relpath="shadow_hand/right_hand.xml",
    ),
}


def get_embodiment(name: str) -> EmbodimentSpec:
    """Return a registered embodiment or raise a clear error."""
    try:
        return EMBODIMENTS[name]
    except KeyError as exc:
        known = ", ".join(sorted(EMBODIMENTS))
        raise ValueError(f"Unknown embodiment '{name}'. Available: {known}.") from exc
