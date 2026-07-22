# Hand Retarget - Stage 1 to 4

An MVP that lets you upload a video of hand motion, runs Google MediaPipe's
Hand Landmarker over every frame (VIDEO running mode, up to two hands, automatic
left/right classification), stores frame-aligned landmark data, retargets both
hands to a selectable robot hand embodiment (Shadow, Allegro, or LEAP) via
`dex-retargeting`, and renders a bimanual MuJoCo clip.

Pipeline slice:
`footage -> pose estimation -> retargeting -> MuJoCo -> rendered footage`.

## Pipeline

```
upload video
  -> decode frames (OpenCV)
  -> MediaPipe Hand Landmarker (VIDEO mode, up to 2 hands)
  -> frame-aligned landmark artifact (landmarks.npz + metadata.json)
  -> dex-retargeting (bimanual robot-hand trajectory)
  -> MuJoCo render (retargeted.mp4)
  -> draw landmarks back onto original frames
  -> encode browser-playable MP4 (H.264, audio copied when present)
```

## Setup

Requires Python 3.11 and `ffmpeg` (bundled via `imageio-ffmpeg`, a system
`ffmpeg` is also used for audio muxing when available).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,retarget,sim]"
```

For landmark-only usage:

```bash
pip install -e ".[dev]"
```

## Run the app

```bash
hand-retarget-app
# or
python -m hand_retarget.app
```

Then open the printed local URL. Use **Process video** to run the full pipeline,
or **Retarget from landmarks** to re-run retargeting + MuJoCo from an existing
`landmarks.npz` (or job directory) without rerunning MediaPipe.

Select the target robot hand from the dropdown: **Shadow Hand**, **Allegro Hand**,
or **LEAP Hand**. All hands use fixed forearm mounts in the scene; only Shadow
maps global wrist rotation onto internal WRJ joints.

On first run, model/assets are downloaded and cached under
`~/.cache/hand_retarget/` (override with `HAND_RETARGET_CACHE_DIR`).

- MediaPipe model override: `HAND_RETARGET_MODEL_PATH`
- dex-urdf root override: `HAND_RETARGET_DEX_URDF_DIR`
- MuJoCo Menagerie root override: `HAND_RETARGET_MUJOCO_MENAGERIE_DIR`
- Explicit MJCF overrides:
  - `HAND_RETARGET_MUJOCO_LEFT_XML`
  - `HAND_RETARGET_MUJOCO_RIGHT_XML`

For headless Linux rendering, set:

```bash
export MUJOCO_GL=egl
```

## Supported input

- Any video OpenCV/ffmpeg can decode (mp4, mov, avi, webm, ...).
- Best results with one or two clearly visible hands.

## Output artifacts

Each run writes a job directory containing:

| File | Description |
| --- | --- |
| `annotated.mp4` | Original footage with landmarks + skeleton drawn on top |
| `retargeted.mp4` | MuJoCo render of retargeted bimanual robot hands |
| `landmarks.npz` | Frame-aligned arrays (see below) |
| `metadata.json` | Human-readable run summary |
| `retargeted_joints.npz` | Frame-aligned bilateral robot joint trajectories |
| `retarget_metadata.json` | Retargeting embodiment and trajectory summary |

### `landmarks.npz` arrays

One entry per source frame (`T = frame count`) and hand slot (`H = 2`). Hand
slot `0` is Left and slot `1` is Right. Missing detections are stored as `NaN`
so frame alignment is never lost.

| Key | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `timestamps_ms` | `(T,)` | int64 | Frame timestamp in milliseconds |
| `detected` | `(T, 2)` | bool | Whether each hand slot was detected |
| `image_landmarks` | `(T, 2, 21, 3)` | float32 | Normalized `x, y in [0,1]`, `z` depth |
| `world_landmarks` | `(T, 2, 21, 3)` | float32 | Real-world 3D coords in meters |
| `handedness` | `(T, 2)` | unicode | Stable slot label `"Left"`, `"Right"`, or `""` |
| `handedness_score` | `(T, 2)` | float32 | Handedness confidence |

The landmark artifact is intentionally decoupled from rendering so later
retargeting stages can consume it without rerunning MediaPipe.

### Retarget-only re-run (Python API)

```python
from hand_retarget.pipeline import run_retarget_from_landmarks

result = run_retarget_from_landmarks(
    "path/to/job_dir_or_landmarks.npz",
    embodiment="allegro",
)
```

This writes fresh `retargeted_joints.npz`, `retarget_metadata.json`, and
`retargeted.mp4` under a new output directory (fps is taken from landmark
metadata when present).

## Tests

```bash
pytest
ruff check .
```
