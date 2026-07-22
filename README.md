# Hand Retarget

![Random demo image](docs/images/image.png)

Vibecoded fun repo.

Turn human hand motion in video into robot-hand trajectories and MuJoCo (simulation) renders. Works even with robotic hands that have 3 fingers.

```
footage → pose estimation → retargeting → MuJoCo → rendered output
```

### Pipeline stages

1. **Video ingest** — Decode frames with OpenCV; support common formats (MP4, MOV, AVI, WebM, and others readable by ffmpeg).
2. **Pose estimation** — Run [Google MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) in VIDEO mode on every frame. Detect up to two hands with automatic left/right classification.
3. **Landmark artifact** — Store frame-aligned 2D and 3D landmarks in a portable `landmarks.npz` plus a human-readable `metadata.json`. Missing detections are kept as `NaN` so frame alignment is never lost.
4. **Retargeting** — Map human hand motion onto bilateral robot joint trajectories via [dex-retargeting](https://github.com/dexsuite/dex-retargeting) (DexPilot). The landmark artifact is decoupled from retargeting, so you can re-run retargeting without reprocessing video.
5. **Simulation** — Render the retargeted motion in MuJoCo as a bimanual robot-hand clip.
6. **Visualization** — Draw detected landmarks and skeleton overlays back onto the original footage and encode browser-playable MP4 (H.264, with audio copied when present).

### Supported robot hands

| Embodiment | Label | Notes |
| --- | --- | --- |
| `shadow` | Shadow Hand | Wrist rotation mapped onto internal WRJ joints |
| `allegro` | Allegro Hand | Fixed forearm mounts; finger motion only |
| `leap` | LEAP Hand | Fixed forearm mounts; finger motion only |

All embodiments use fixed forearm mounts in the MuJoCo scene by default. Optional carrier motion can track wrist position in space while keeping hands camera-facing, since there are usually no wrist joints that translates to a very weird forearms movement and is not very recommended.

### Web application

A [Gradio](https://gradio.app/) app provides:

- **Process video** — Run the full pipeline from upload through retargeting and MuJoCo render.
- **Retarget from landmarks** — Re-run retargeting and simulation from an existing `landmarks.npz` or job directory, skipping MediaPipe.

### Output artifacts

Each run writes a job directory with annotated video, MuJoCo render, landmark arrays, retargeted joint trajectories, and JSON metadata summaries.

### Setup

From the repository root, create a virtual environment and install in editable mode:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -e ".[dev,retarget,sim]"
```

This installs the core app plus optional dependencies for development, retargeting (`dex-retargeting`, PyTorch), and simulation (MuJoCo).

For landmark extraction and overlay only (no retargeting or MuJoCo):

```bash
pip install -e ".[dev]"
```

### First-run assets

On first use, models and robot assets are downloaded and cached under `~/.cache/hand_retarget/`. Override the cache location with:

```bash
export HAND_RETARGET_CACHE_DIR=/path/to/cache
```

Optional environment overrides:

| Variable | Purpose |
| --- | --- |
| `HAND_RETARGET_MODEL_PATH` | MediaPipe Hand Landmarker model |
| `HAND_RETARGET_DEX_URDF_DIR` | dex-urdf asset root |
| `HAND_RETARGET_MUJOCO_MENAGERIE_DIR` | MuJoCo Menagerie asset root |
| `HAND_RETARGET_MUJOCO_LEFT_XML` | Left-hand MJCF override |
| `HAND_RETARGET_MUJOCO_RIGHT_XML` | Right-hand MJCF override |

