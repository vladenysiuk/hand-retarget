"""Resolve (and lazily download) the MediaPipe Hand Landmarker model bundle."""

from __future__ import annotations

import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

# Official float16 model bundle (palm detection + hand landmark models).
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_FILENAME = "hand_landmarker.task"

# A valid bundle is a few MB; anything much smaller is almost certainly an
# error page or a truncated download.
_MIN_VALID_BYTES = 1_000_000


class ModelResolutionError(RuntimeError):
    """Raised when the Hand Landmarker model cannot be located or downloaded."""


def default_cache_dir() -> Path:
    """Return the directory used to cache the downloaded model bundle."""
    override = os.environ.get("HAND_RETARGET_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "hand_retarget"


def resolve_model_path(*, download: bool = True) -> Path:
    """Return a local path to ``hand_landmarker.task``, downloading if needed.

    Resolution order:

    1. ``HAND_RETARGET_MODEL_PATH`` env var (must point to an existing file).
    2. A previously cached copy under :func:`default_cache_dir`.
    3. A fresh download from :data:`MODEL_URL` (unless ``download`` is False).
    """
    override = os.environ.get("HAND_RETARGET_MODEL_PATH")
    if override:
        path = Path(override).expanduser()
        if not path.is_file():
            raise ModelResolutionError(
                f"HAND_RETARGET_MODEL_PATH is set to '{path}', but no file exists there."
            )
        return path

    cache_path = default_cache_dir() / MODEL_FILENAME
    if _is_valid_model(cache_path):
        return cache_path

    if not download:
        raise ModelResolutionError(
            f"Model not found at '{cache_path}' and downloading is disabled."
        )

    return _download_model(cache_path)


def _is_valid_model(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size >= _MIN_VALID_BYTES
    except OSError:
        return False


def _download_model(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix="hand_landmarker_", suffix=".task.part", dir=destination.parent
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        try:
            urllib.request.urlretrieve(MODEL_URL, tmp_path)  # noqa: S310 (trusted URL)
        except (urllib.error.URLError, OSError) as exc:
            raise ModelResolutionError(
                "Failed to download the MediaPipe Hand Landmarker model from\n"
                f"  {MODEL_URL}\n"
                f"Reason: {exc}\n"
                "Check your network connection, or set HAND_RETARGET_MODEL_PATH "
                "to a manually downloaded 'hand_landmarker.task'."
            ) from exc

        if not _is_valid_model(tmp_path):
            size = tmp_path.stat().st_size if tmp_path.exists() else 0
            raise ModelResolutionError(
                f"Downloaded model looks invalid ({size} bytes). "
                "Delete the cache and retry, or set HAND_RETARGET_MODEL_PATH."
            )

        os.replace(tmp_path, destination)
        return destination
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
