"""Draw stored hand landmarks back onto the original video frames."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import cv2
import numpy as np

from hand_retarget.pose.artifact import HAND_CONNECTIONS, LandmarkArtifact

# BGR colors (OpenCV order).
_POINT_COLOR = (0, 255, 0)
_CONNECTION_COLOR = (255, 224, 0)
_TEXT_COLOR = (255, 255, 255)
_TEXT_BG = (0, 0, 0)
_MISSING_COLOR = (0, 0, 255)


def draw_hand(
    frame_bgr: np.ndarray,
    image_landmarks: np.ndarray,
    *,
    connections: Iterable[tuple[int, int]] = HAND_CONNECTIONS,
) -> np.ndarray:
    """Draw the 21-point skeleton onto ``frame_bgr`` in place and return it.

    ``image_landmarks`` is a ``(21, 3)`` array of normalized coordinates; the
    ``x, y`` components are scaled by the frame size. ``NaN`` points are skipped.
    """
    height, width = frame_bgr.shape[:2]
    pts: list[tuple[int, int] | None] = []
    for lm in image_landmarks:
        x, y = lm[0], lm[1]
        if not (np.isfinite(x) and np.isfinite(y)):
            pts.append(None)
            continue
        px = int(round(float(x) * width))
        py = int(round(float(y) * height))
        pts.append((px, py))

    radius = max(2, round(min(width, height) / 220))
    thickness = max(1, round(min(width, height) / 400))

    for a, b in connections:
        if a < len(pts) and b < len(pts) and pts[a] is not None and pts[b] is not None:
            cv2.line(frame_bgr, pts[a], pts[b], _CONNECTION_COLOR, thickness, cv2.LINE_AA)

    for point in pts:
        if point is not None:
            cv2.circle(frame_bgr, point, radius, _POINT_COLOR, -1, cv2.LINE_AA)

    return frame_bgr


def _put_label(
    frame_bgr: np.ndarray,
    text: str,
    color: tuple[int, int, int],
    *,
    row: int = 0,
) -> None:
    height, width = frame_bgr.shape[:2]
    scale = max(0.5, min(width, height) / 900)
    thickness = max(1, round(scale * 2))
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = 12, 12 + th + row * (th + baseline + 14)
    cv2.rectangle(
        frame_bgr,
        (x - 6, y - th - 6),
        (x + tw + 6, y + baseline + 4),
        _TEXT_BG,
        -1,
    )
    cv2.putText(
        frame_bgr, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA
    )


def annotate_frame(
    frame_bgr: np.ndarray,
    artifact: LandmarkArtifact,
    frame_index: int,
) -> np.ndarray:
    """Return a copy of ``frame_bgr`` annotated with frame ``frame_index`` data."""
    annotated = frame_bgr.copy()
    if frame_index >= artifact.num_frames or not np.any(artifact.detected[frame_index]):
        _put_label(annotated, "No hand detected", _MISSING_COLOR)
        return annotated

    label_row = 0
    for slot, detected in enumerate(artifact.detected[frame_index]):
        if not detected:
            continue
        draw_hand(annotated, artifact.image_landmarks[frame_index, slot])
        label = str(artifact.handedness[frame_index, slot]) or "Hand"
        score = float(artifact.handedness_score[frame_index, slot])
        text = f"{label} ({score:.2f})" if np.isfinite(score) else label
        _put_label(annotated, text, _TEXT_COLOR, row=label_row)
        label_row += 1
    return annotated


def iter_annotated_frames(
    frames_bgr: Iterable[np.ndarray],
    artifact: LandmarkArtifact,
) -> Iterator[np.ndarray]:
    """Yield annotated BGR frames, pairing each source frame with its landmarks."""
    for i, frame in enumerate(frames_bgr):
        yield annotate_frame(frame, artifact, i)
