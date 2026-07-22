"""Resolve and cache robot assets for retargeting and MuJoCo rendering."""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from hand_retarget.pose.model import default_cache_dir
from hand_retarget.retarget.embodiment import get_embodiment

DEX_URDF_ZIP_URL = "https://codeload.github.com/dexsuite/dex-urdf/zip/refs/heads/main"
MUJOCO_MENAGERIE_ZIP_URL = (
    "https://codeload.github.com/google-deepmind/mujoco_menagerie/zip/refs/heads/main"
)


class AssetResolutionError(RuntimeError):
    """Raised when required robot assets cannot be found or downloaded."""


def _assets_cache_dir() -> Path:
    return default_cache_dir() / "assets"


def resolve_dex_urdf_dir(*, download: bool = True) -> Path:
    """Return local dex-urdf root containing `robots/hands`."""
    override = os.environ.get("HAND_RETARGET_DEX_URDF_DIR")
    if override:
        path = Path(override).expanduser()
        if not (path / "robots" / "hands").is_dir():
            raise AssetResolutionError(
                f"HAND_RETARGET_DEX_URDF_DIR='{path}' does not contain robots/hands."
            )
        return path

    target = _assets_cache_dir() / "dex-urdf-main"
    if (target / "robots" / "hands").is_dir():
        return target
    if not download:
        raise AssetResolutionError("dex-urdf assets not found and downloading is disabled.")
    return _download_and_extract_zip(
        DEX_URDF_ZIP_URL,
        target,
        required_subpath=Path("robots/hands"),
        label="dex-urdf",
    )


def resolve_mujoco_menagerie_dir(*, download: bool = True) -> Path:
    """Return local MuJoCo Menagerie root containing `shadow_hand` assets."""
    override = os.environ.get("HAND_RETARGET_MUJOCO_MENAGERIE_DIR")
    if override:
        path = Path(override).expanduser()
        if not (path / "shadow_hand").is_dir():
            raise AssetResolutionError(
                "HAND_RETARGET_MUJOCO_MENAGERIE_DIR must contain shadow_hand/."
            )
        return path

    target = _assets_cache_dir() / "mujoco_menagerie-main"
    if (target / "shadow_hand").is_dir():
        return target
    if not download:
        raise AssetResolutionError("MuJoCo Menagerie assets not found and downloading is disabled.")
    return _download_and_extract_zip(
        MUJOCO_MENAGERIE_ZIP_URL,
        target,
        required_subpath=Path("shadow_hand"),
        label="mujoco_menagerie",
    )


def resolve_mujoco_xml(
    embodiment_name: str,
    hand_label: str,
    *,
    download: bool = True,
) -> Path:
    """Resolve left/right MJCF path for a registered hand embodiment."""
    if hand_label not in {"Left", "Right"}:
        raise ValueError("hand_label must be 'Left' or 'Right'.")
    embodiment = get_embodiment(embodiment_name)
    if embodiment.name == "shadow":
        env_key = "HAND_RETARGET_MUJOCO_LEFT_XML"
        if hand_label == "Right":
            env_key = "HAND_RETARGET_MUJOCO_RIGHT_XML"
        override = os.environ.get(env_key)
        if override:
            path = Path(override).expanduser()
            if not path.is_file():
                raise AssetResolutionError(f"{env_key} points to missing file: {path}")
            return path
    menagerie = resolve_mujoco_menagerie_dir(download=download)
    filename = "left_hand.xml" if hand_label == "Left" else "right_hand.xml"
    path = menagerie / embodiment.mujoco_package / filename
    if not path.is_file():
        raise AssetResolutionError(f"Missing expected MJCF file: {path}")
    return path


def resolve_shadow_mujoco_xml(hand_label: str, *, download: bool = True) -> Path:
    """Resolve left/right Shadow Hand MJCF path, with env var overrides."""
    return resolve_mujoco_xml("shadow", hand_label, download=download)


def _download_and_extract_zip(
    url: str,
    destination: Path,
    *,
    required_subpath: Path,
    label: str,
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        shutil.rmtree(destination, ignore_errors=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"{label}_", dir=destination.parent))
    zip_path = tmp_dir / f"{label}.zip"
    extracted = tmp_dir / "extracted"
    try:
        try:
            urllib.request.urlretrieve(url, zip_path)  # noqa: S310 (trusted URL)
        except (urllib.error.URLError, OSError) as exc:
            raise AssetResolutionError(
                f"Failed to download {label} assets from {url}: {exc}"
            ) from exc

        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extracted)

        roots = [p for p in extracted.iterdir() if p.is_dir()]
        if len(roots) != 1:
            raise AssetResolutionError(f"Unexpected archive layout for {label}: {roots}")

        root = roots[0]
        if not (root / required_subpath).exists():
            raise AssetResolutionError(
                f"Downloaded {label} archive missing '{required_subpath}'."
            )
        shutil.move(str(root), destination)
        return destination
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
