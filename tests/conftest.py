"""Pytest configuration: keep MediaPipe/Matplotlib caches inside the tmp area."""

from __future__ import annotations

import os
import tempfile

# Avoid noisy Matplotlib cache warnings when MediaPipe imports it.
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="mpl_"))
