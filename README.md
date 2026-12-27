# Prime 1 Motion Lab · ACS × Humanoice

Local, cross-platform classroom web lab for **video → 2D human keypoints → Prime 1 (QYRO Q1) 22-joint trajectory → MuJoCo preview**. Runs on **CPU** across **Windows x64, MacBook (Apple Silicon & Intel), and Linux x64**—no NVIDIA GPU, CUDA, ROS 2, or cloud VM required.

- [Student Quick Start (English)](STUDENT-GUIDE.md)

## Quick Start (Windows, MacBook, Linux)

1. [Install `uv`](https://docs.astral.sh/uv/getting-started/installation/).
2. Open a terminal (`PowerShell` on Windows, `Terminal` on macOS/Linux) in this `motion_lab` folder and run:

```sh
uv sync --locked
uv run --locked python setup_assets.py
uv run --locked python serve.py
```

3. Open [http://127.0.0.1:8020](http://127.0.0.1:8020) in your browser.
   - If port `8020` is busy, run `uv run --locked python serve.py --port 8021`.
   - Download your `.npz` / `.json` files before stopping the server with `Ctrl+C`.

## 15-Minute Classroom Exercise

1. **Track a pose**: Click **Load wave sample** (or upload a short frontal `.mp4`/`.mov` clip via **Track an MP4 or MOV**). Scrub the playhead to the wave peak and record one frame's wrist `x, y, confidence`.
2. **Retarget to Prime 1**: Choose **Right arm**, click **Retarget**, and inspect the `right_shoulder_yaw_joint` curve and the table of all **22 Prime 1 joints** (positions in `rad`, velocities in `rad/s`). Compare `Smoothing = 0` vs `Smoothing = 5`.
3. **Edit & Replay in MuJoCo**: Click **Render MuJoCo preview** to watch Prime 1 wave. Then select a joint (e.g. `right_shoulder_yaw_joint` or `right_shoulder_roll_joint`), apply a `-15°` offset over `2.60–4.08 s`, and click **Apply & replay** to compare the solid edited curve against the dashed original.

## CLI Reference (For Engineers)

```sh
# Retarget from the bundled wave keypoints and render an MP4 preview
uv run --locked python pipeline.py retarget examples/wave-pose.json output --side right --smoothing 2
uv run --locked python pipeline.py preview output/motion.npz output/preview.mp4

# Or track a custom MP4/MOV video with MediaPipe first
uv run --locked python pipeline.py track my-wave.mp4 output/pose.json
uv run --locked python pipeline.py retarget output/pose.json output --side right --smoothing 2
```

## Output Schema (`QyroTech/qyro_rl_mjlab` Compatible)

`output/motion.npz` matches the exact tensor layout expected by `QyroTech/qyro_rl_mjlab`'s `MotionLoader` (`Q1-Tracking-No-State-Estimation`):

| Key | Shape | Dtype | Description |
|---|---|---|---|
| `fps` | `(1,)` | `float64` | `[50.0]` Hz control/reference rate |
| `joint_pos` | `(T, 22)` | `float32` | Joint positions (`rad`) in Q1 `mc_framework_q1` / `qyro_rl_mjlab` order |
| `joint_vel` | `(T, 22)` | `float32` | Joint velocities (`rad/s`) |
| `body_pos_w` | `(T, 26, 3)` | `float32` | World positions (`m`) for all 26 Q1 bodies (`pelvis` .. `head_link`) |
| `body_quat_w` | `(T, 26, 4)` | `float32` | World orientations (`wxyz` quaternion) for all 26 Q1 bodies |
| `body_lin_vel_w` | `(T, 26, 3)` | `float32` | World linear velocities (`m/s`) |
| `body_ang_vel_w` | `(T, 26, 3)` | `float32` | World angular velocities (`rad/s`) |

`setup_assets.py` downloads and verifies the pinned MJCF (`xml/q1_v3_mc.xml`) and 24 STL meshes from [`QyroTech/qyro-q1-urdf`](https://github.com/QyroTech/qyro-q1-urdf/tree/88853553312577e071c3905a8a65ae22b2c3e8ee) plus Google's MediaPipe Pose Landmarker model.
