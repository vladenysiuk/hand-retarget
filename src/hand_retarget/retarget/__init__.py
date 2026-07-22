"""Retargeting stage: landmark-to-robot trajectory conversion."""

from __future__ import annotations

from hand_retarget.retarget.artifact import RetargetArtifact
from hand_retarget.retarget.embodiment import (
    EMBODIMENTS,
    EmbodimentSpec,
    embodiment_choices,
    get_embodiment,
    list_embodiments,
)
from hand_retarget.retarget.runner import RetargetConfig, run_retarget

__all__ = [
    "EMBODIMENTS",
    "EmbodimentSpec",
    "RetargetArtifact",
    "RetargetConfig",
    "embodiment_choices",
    "get_embodiment",
    "list_embodiments",
    "run_retarget",
]
