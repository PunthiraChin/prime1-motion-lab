# Prime 1 Motion Lab — Student Guide
**ACS × Humanoice · Software / Physical AI**

Turn a short human video into a 50 Hz motion reference for **Prime 1 (QyroTech QYRO Q1, 22 joints)**. You will inspect tracked human keypoints, retarget the motion onto Prime 1, edit a joint trajectory, and replay it in MuJoCo—all in your browser with **no Python coding or GPU required**.

## Before Class · Windows, MacBook, and Linux

1. **[Install `uv`](https://docs.astral.sh/uv/getting-started/installation/)**. Open a new terminal (`PowerShell` on Windows, `Terminal` on MacBook/Linux) and run `uv --version` to verify. `uv` automatically manages Python 3.12 and all libraries.
2. Download or clone the repository and open your terminal inside the `motion_lab` folder:
   - **Windows**: Open the `motion_lab` folder in File Explorer, click the address bar, type `powershell`, and press **Enter**.
   - **MacBook**: Right-click the `motion_lab` folder in Finder and choose **New Terminal at Folder**.
3. Run these three commands:

   ```sh
   uv sync --locked
   uv run --locked python setup_assets.py
   uv run --locked python serve.py
   ```

4. When the terminal prints **`Open http://127.0.0.1:8020`**, open that link in your browser. Keep the terminal window open while using the lab.
   - Next time you open the lab, you only need `uv run --locked python serve.py`.

**Quick check before class:** Click **Load wave sample → Retarget → Render MuJoCo preview**. If you see Prime 1 wave in the video player, your machine is ready.

## In Class · 15 Minutes

| Step | What to do | What to check |
|---|---|---|
| **1. Load or Record** | Click **Load wave sample** (or film one person from the front for **5–8 s** waving with one arm and upload via **Track an MP4 or MOV**). | Keep the shoulder, elbow, and wrist visible in frame. |
| **2. Inspect Keypoints** | Drag the **Playhead** slider at the bottom to the middle of the wave. | Look at **Raw human keypoints**: read the wrist (`right_hand_joint`) `x`, `y`, and `Confidence` (`0–1`). Note that `y` increases downward in image coordinates. |
| **3. Retarget to Prime 1** | Select **Right arm** and click **Retarget**, then click **Render MuJoCo preview**. | Inspect the `right_shoulder_yaw_joint` graph and expand **Inspect all 22 Prime 1 joints** to see angles (`rad`) and velocities (`rad/s`). Try changing **Smoothing** from `0` to `5` and retargeting again. |
| **4. Edit & Replay** | Pick a joint (for example `right_shoulder_yaw_joint` or `right_shoulder_roll_joint`), set **Start = 2.60 s**, **End = 4.08 s**, **Offset = -15°**, and click **Apply & replay**. | Compare the solid magenta edited curve against the dashed original curve, and watch how Prime 1's arm movement changes in MuJoCo. Click **Restore retarget** to revert. |

**Deliverable:** Download the edited **`motion.npz`** and take one screenshot of your before/after joint plot. In one sentence, state which joint you changed and what happened to Prime 1's motion.

## Troubleshooting

- **Port already in use**: Run `uv run --locked python serve.py --port 8021` and open the new URL printed in the terminal.
- **Video upload issues**: Use an upright `.mp4` or `.mov` under 64 MiB (first 15 seconds are processed). Make sure the waving arm stays inside the frame.
- **Windows graphics**: Runs natively on Windows x64 PowerShell with standard display drivers. If prompted for a missing DLL, install the Microsoft Visual C++ Redistributable (x64).
- **Linux desktop packages**: On Ubuntu/Debian desktops, ensure OpenGL libraries are installed (`sudo apt-get install -y libgl1 libglfw3 libglib2.0-0`).
- **Saving your files**: Temporary runs are cleaned up when you stop `serve.py` (`Ctrl+C`), so click **Download motion NPZ** before closing the terminal.

## How This Connects to RL Training

The `motion.npz` file you export contains `50 Hz` reference positions and velocities for **all 22 Prime 1 joints** and **all 26 links**—the exact format loaded by **`QyroTech/qyro_rl_mjlab`** during PPO BeyondMimic training. Remember: MuJoCo preview here shows *kinematic* playback (posing the joints frame-by-frame without gravity/balance control); PPO training in the next step teaches Prime 1's neural network policy to track this motion dynamically while keeping balance!
