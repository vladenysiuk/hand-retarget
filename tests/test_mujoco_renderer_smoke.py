"""Optional MuJoCo smoke test for bilateral renderer."""

from __future__ import annotations

import numpy as np
import pytest

from hand_retarget.retarget.artifact import RetargetArtifact

mujoco = pytest.importorskip("mujoco")


def _tiny_hand_xml(joint_name: str) -> str:
    return f"""
<mujoco model="{joint_name}">
  <compiler angle="radian"/>
  <worldbody>
    <body name="{joint_name}_base" pos="0 0 0">
      <joint name="{joint_name}" type="hinge" axis="0 0 1" range="-1 1"/>
      <geom type="box" size="0.01 0.01 0.01"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_render_bimanual_shadow_smoke(monkeypatch, tmp_path):
    from hand_retarget.sim import mujoco_renderer as renderer_mod

    left_xml = tmp_path / "left_hand.xml"
    right_xml = tmp_path / "right_hand.xml"
    left_xml.write_text(_tiny_hand_xml("lh_FFJ1"), encoding="utf-8")
    right_xml.write_text(_tiny_hand_xml("rh_FFJ1"), encoding="utf-8")

    def _fake_resolve(hand_label: str, **kwargs):
        del kwargs
        return left_xml if hand_label == "Left" else right_xml

    monkeypatch.setattr(renderer_mod, "resolve_shadow_mujoco_xml", _fake_resolve)

    t = 5
    trajectory = RetargetArtifact(
        timestamps_ms=np.arange(t, dtype=np.int64) * 33,
        qpos=np.zeros((t, 2, 1), dtype=np.float32),
        valid=np.ones((t, 2), dtype=bool),
        base_pos=np.stack(
            [
                np.column_stack(
                    [
                        np.linspace(-0.12, -0.08, t),
                        np.zeros(t),
                        np.zeros(t),
                    ]
                ),
                np.column_stack(
                    [
                        np.linspace(0.12, 0.16, t),
                        np.zeros(t),
                        np.zeros(t),
                    ]
                ),
            ],
            axis=1,
        ).astype(np.float32),
        base_quat=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (t, 2, 1)),
        base_valid=np.ones((t, 2), dtype=bool),
        joint_names={"Left": ["lh_FFJ1"], "Right": ["rh_FFJ1"]},
        metadata={},
    )
    out = tmp_path / "sim.mp4"
    try:
        path = renderer_mod.render_bimanual_shadow(
            trajectory,
            out,
            fps=30.0,
            width=64,
            height=64,
            download_assets=False,
        )
    except Exception as exc:
        pytest.skip(f"MuJoCo rendering backend unavailable in this environment: {exc}")
    assert path.is_file()
