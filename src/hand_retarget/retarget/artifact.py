"""Frame-aligned retargeting artifact for bilateral robot joint trajectories."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

NUM_HANDS = 2
HAND_LABELS: tuple[str, ...] = ("Left", "Right")

RETARGET_NPZ_FILENAME = "retargeted_joints.npz"
RETARGET_METADATA_FILENAME = "retarget_metadata.json"


@dataclass
class RetargetArtifact:
    """Per-frame retargeted joint trajectories for two hands."""

    timestamps_ms: np.ndarray  # (T,) int64
    qpos: np.ndarray  # (T, 2, J) float32
    valid: np.ndarray  # (T, 2) bool
    base_pos: np.ndarray | None = None  # (T, 2, 3) float32
    base_quat: np.ndarray | None = None  # (T, 2, 4) float32, wxyz
    base_valid: np.ndarray | None = None  # (T, 2) bool
    joint_names: dict[str, list[str]] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.timestamps_ms = np.asarray(self.timestamps_ms, dtype=np.int64)
        self.qpos = np.asarray(self.qpos, dtype=np.float32)
        self.valid = np.asarray(self.valid, dtype=bool)
        if self.base_pos is not None:
            self.base_pos = np.asarray(self.base_pos, dtype=np.float32)
        if self.base_quat is not None:
            self.base_quat = np.asarray(self.base_quat, dtype=np.float32)
        if self.base_valid is not None:
            self.base_valid = np.asarray(self.base_valid, dtype=bool)
        self._validate()

    def _validate(self) -> None:
        if self.timestamps_ms.ndim != 1:
            raise ValueError("RetargetArtifact.timestamps_ms must be rank-1.")
        t = self.timestamps_ms.shape[0]
        if self.qpos.ndim != 3:
            raise ValueError("RetargetArtifact.qpos must have shape (T, 2, J).")
        if self.qpos.shape[0] != t or self.qpos.shape[1] != NUM_HANDS:
            raise ValueError(
                f"RetargetArtifact.qpos has shape {self.qpos.shape}, expected (T, {NUM_HANDS}, J)."
            )
        if self.valid.shape != (t, NUM_HANDS):
            raise ValueError(
                f"RetargetArtifact.valid has shape {self.valid.shape}, expected ({t}, {NUM_HANDS})."
            )
        if self.base_pos is not None and self.base_pos.shape != (t, NUM_HANDS, 3):
            raise ValueError(
                f"RetargetArtifact.base_pos has shape {self.base_pos.shape}, "
                f"expected ({t}, {NUM_HANDS}, 3)."
            )
        if self.base_quat is not None and self.base_quat.shape != (t, NUM_HANDS, 4):
            raise ValueError(
                f"RetargetArtifact.base_quat has shape {self.base_quat.shape}, "
                f"expected ({t}, {NUM_HANDS}, 4)."
            )
        if self.base_valid is not None and self.base_valid.shape != (t, NUM_HANDS):
            raise ValueError(
                f"RetargetArtifact.base_valid has shape {self.base_valid.shape}, "
                f"expected ({t}, {NUM_HANDS})."
            )
        if (self.base_pos is None) != (self.base_quat is None):
            raise ValueError(
                "RetargetArtifact.base_pos and base_quat must be both present or both absent."
            )
        if self.base_valid is not None and self.base_pos is None:
            raise ValueError("RetargetArtifact.base_valid requires base_pos/base_quat.")

    @property
    def num_frames(self) -> int:
        return int(self.timestamps_ms.shape[0])

    @property
    def num_joints(self) -> int:
        return int(self.qpos.shape[2])

    def save(self, directory: str | Path) -> tuple[Path, Path]:
        """Write NPZ + metadata JSON."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        npz_path = directory / RETARGET_NPZ_FILENAME
        json_path = directory / RETARGET_METADATA_FILENAME

        np.savez_compressed(
            npz_path,
            timestamps_ms=self.timestamps_ms,
            qpos=self.qpos,
            valid=self.valid,
            **self._optional_pose_arrays_for_save(),
        )

        meta = dict(self.metadata)
        meta.update(
            num_frames=self.num_frames,
            num_hands=NUM_HANDS,
            hand_slots=list(HAND_LABELS),
            num_joints=self.num_joints,
            joint_names=self.joint_names,
            has_base_motion=bool(self.base_pos is not None),
        )
        json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return npz_path, json_path

    @classmethod
    def load(cls, path: str | Path) -> RetargetArtifact:
        """Load from directory or NPZ path."""
        path = Path(path)
        if path.is_dir():
            npz_path = path / RETARGET_NPZ_FILENAME
            json_path = path / RETARGET_METADATA_FILENAME
        else:
            npz_path = path
            json_path = path.with_name(RETARGET_METADATA_FILENAME)

        with np.load(npz_path, allow_pickle=False) as data:
            timestamps_ms = data["timestamps_ms"]
            qpos = data["qpos"]
            valid = data["valid"]
            base_pos = data["base_pos"] if "base_pos" in data.files else None
            base_quat = data["base_quat"] if "base_quat" in data.files else None
            base_valid = data["base_valid"] if "base_valid" in data.files else None

        metadata: dict = {}
        joint_names: dict[str, list[str]] = {}
        if json_path.is_file():
            metadata = json.loads(json_path.read_text(encoding="utf-8"))
            raw_joint_names = metadata.get("joint_names", {})
            if isinstance(raw_joint_names, dict):
                joint_names = {
                    str(k): [str(name) for name in v]
                    for k, v in raw_joint_names.items()
                    if isinstance(v, list)
                }

        return cls(
            timestamps_ms=timestamps_ms,
            qpos=qpos,
            valid=valid,
            base_pos=base_pos,
            base_quat=base_quat,
            base_valid=base_valid,
            joint_names=joint_names,
            metadata=metadata,
        )

    def _optional_pose_arrays_for_save(self) -> dict[str, np.ndarray]:
        arrays: dict[str, np.ndarray] = {}
        if self.base_pos is not None:
            arrays["base_pos"] = self.base_pos
        if self.base_quat is not None:
            arrays["base_quat"] = self.base_quat
        if self.base_valid is not None:
            arrays["base_valid"] = self.base_valid
        return arrays
