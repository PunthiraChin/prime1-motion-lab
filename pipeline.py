"""Local cross-platform classroom pipeline for Prime 1 (QYRO Q1) 22-DoF motion retargeting."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Auto-enable EGL on headless Linux (WSL / SSH / cloud); leave Windows (WGL) and macOS (CGL) native.
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import pose_tracking

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
MODEL_XML = ASSETS / "xml/q1_v3_mc.xml"
CONFIG_JSON = ASSETS / "q1.json"
FPS = 50
MAX_SECONDS = 15


def load_pose(path: Path) -> dict:
    pose = json.loads(path.read_text(encoding="utf-8"))
    rows = pose["frames"]
    width, height = float(pose["width"]), float(pose["height"])
    if not (1 <= width <= 8192 and 1 <= height <= 8192 and 2 <= len(rows) <= 2000):
        raise ValueError("Expected a clip with at least two frames and valid dimensions.")
    times = np.array([row["time_s"] for row in rows], dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Pose timestamps must be finite and strictly increasing.")
    if not 0.5 <= times[-1] - times[0] <= MAX_SECONDS + 0.01:
        raise ValueError("Use a clip between 0.5 and 15 seconds long.")
    return pose


def normalize_video(video: Path, normalized: Path) -> None:
    """Make an upright, constant-rate video for the pose trackers."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(video), "-an", "-sn",
            "-t", str(MAX_SECONDS), "-vf",
            "scale=720:720:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1",
            "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(normalized),
        ],
        check=True, timeout=90, capture_output=True,
    )


def extract(video: Path, output: Path, normalized: Path, tracker: str = "mediapipe") -> None:
    """Normalize the video and run the selected pose tracker."""
    if tracker not in ("mediapipe", "apple"):
        raise ValueError("Choose MediaPipe or Apple Vision.")
    if tracker == "apple" and not pose_tracking.apple_available():
        raise ValueError("Apple Vision requires macOS 14+ and Swift. Choose MediaPipe.")
    normalize_video(video, normalized)
    if tracker == "mediapipe":
        pose_tracking.track_mediapipe(normalized, output)
    else:
        subprocess.run(
            ["swift", str(ROOT / "extract_pose.swift"), str(normalized), str(output)],
            check=True, timeout=180, capture_output=True,
        )
        pose = load_pose(output)
        pose.update(tracker="apple", estimator="Apple Vision")
        output.write_text(json.dumps(pose), encoding="utf-8")
    load_pose(output)


def retarget(pose_path: Path, output: Path, side: str = "right", smoothing: float = 2.0) -> dict:
    """Fit one or both arms from image-plane directions onto Prime 1 (22 joints) and export qyro_rl_mjlab NPZ."""
    if side not in ("left", "right", "both") or not 0 <= smoothing <= 8:
        raise ValueError("Choose left, right, or both, and a smoothing value between 0 and 8.")
    pose = load_pose(pose_path)
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG_JSON.read_text(encoding="utf-8"))
    model = mj.MjModel.from_xml_path(str(MODEL_XML))
    data = mj.MjData(model)
    joints = config["joint_names"]
    rest = np.array(config["rest_rad"], dtype=float)
    limits = np.array(config["limits_rad"], dtype=float)
    addresses = np.array([model.joint(n).qposadr.item() for n in joints])
    data.qpos[:7] = [0.0, 0.0, 0.42, 1.0, 0.0, 0.0, 0.0]
    data.qpos[addresses] = rest
    mj.mj_forward(model, data)

    foot_heights = []
    foot_ids = [model.body(s + "_ankle_roll_link").id for s in ("left", "right")]
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] in foot_ids and model.geom_type[geom] == mj.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
            world = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            foot_heights.append(world[:, 2].min())
    if foot_heights:
        data.qpos[2] -= min(foot_heights)
    root = data.qpos[:7].copy()
    mj.mj_forward(model, data)

    rows = pose["frames"]
    source_times = np.array([row["time_s"] for row in rows], dtype=float)
    duration = float(source_times[-1] - source_times[0])
    time = np.arange(int(np.floor(duration * FPS + 1e-8)) + 1) / FPS
    q = np.tile(rest, (len(time), 1))
    seen = {}
    gaps = {}
    active_all = []
    tip_local = np.array([0.055, 0.0, 0.0])
    sides = ("left", "right") if side == "both" else (side,)

    for arm_side in sides:
        data.qpos[:7] = root
        data.qpos[addresses] = rest
        mj.mj_forward(model, data)

        shoulder = model.body(arm_side + "_shoulder_roll_link").id
        elbow = model.body(arm_side + "_elbow_link").id
        hand = model.body(arm_side + "_wrist_yaw_link").id

        def arm_points():
            tip = data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ tip_local
            return np.array([data.xpos[shoulder], data.xpos[elbow], tip])

        lengths = np.linalg.norm(np.diff(arm_points(), axis=0), axis=1)
        keys = [arm_side + "_" + name + "_joint" for name in ("shoulder_1", "forearm", "hand")]
        xy_conf = np.array(
            [[row.get("image_xy_conf", {}).get(k, [0, 0, 0]) for k in keys] for row in rows],
            dtype=float,
        )
        if xy_conf.shape != (len(rows), 3, 3) or not np.isfinite(xy_conf).all():
            raise ValueError("Expected finite [x, y, confidence] triples for shoulder, elbow and wrist.")
        pixels = np.empty((len(time), 3, 2))
        for index, key in enumerate(keys):
            good = xy_conf[:, index, 2] >= 0.45
            valid_times = source_times[good]
            if len(valid_times) < 3 or valid_times[-1] - valid_times[0] < duration / 2:
                raise ValueError(f"{key} is missing or below confidence for too much of the clip.")
            seen[key] = int(good.sum())
            gaps[key] = float(np.diff(np.r_[source_times[0], valid_times, source_times[-1]]).max())
            curve = PchipInterpolator(valid_times, xy_conf[good, index, :2], axis=0)
            samples = curve(np.clip(time + source_times[0], valid_times[0], valid_times[-1]))
            samples *= [pose["width"], pose["height"]]
            pixels[:, index] = gaussian_filter1d(samples, smoothing, axis=0) if smoothing else samples

        delta = np.diff(pixels, axis=1)
        scale = np.percentile(np.linalg.norm(delta, axis=2), 98, axis=0)
        if np.any(scale <= 1):
            raise ValueError(f"{arm_side.capitalize()} arm segments are too small in the image. Film closer with the arm visible.")
        yz = delta / scale[None, :, None] * [1, -1]
        yz /= np.maximum(np.linalg.norm(yz, axis=-1, keepdims=True) / 0.985, 1)
        forward = np.sqrt(1 - np.square(yz).sum(axis=-1))
        target = np.concatenate((forward[:, :, None], yz), axis=2) * lengths[None, :, None]
        active = np.array([
            joints.index(arm_side + "_" + n)
            for n in ("shoulder_pitch_joint", "shoulder_roll_joint", "shoulder_yaw_joint", "elbow_joint")
        ])
        active_all.extend(int(idx) for idx in active)
        low, high = limits[active].T
        low, high = low + 0.04, high - 0.04
        last = np.clip(rest[active], low, high)
        for i, goal in enumerate(target):
            def residual(angles):
                data.qpos[addresses[active]] = angles
                mj.mj_kinematics(model, data)
                error = np.diff(arm_points(), axis=0) - goal
                return np.r_[
                    (error * [0.28, 1.0, 1.0]).ravel(),
                    1.4 * error.sum(axis=0) * [0.32, 1.0, 1.0],
                    0.008 * (angles - rest[active]),
                    0.025 * (angles - last),
                ]

            last = least_squares(residual, last, bounds=(low, high), max_nfev=65).x
            q[i, active] = last

    if smoothing:
        q = gaussian_filter1d(q, smoothing, axis=0, mode="nearest")
    report = dict(
        fps=FPS,
        time_s=time.tolist(),
        source_time_offset_s=float(source_times[0]),
        joint_names=joints,
        limits_rad=limits.tolist(),
        active_joints=[joints[i] for i in active_all],
        confidence_frames=seen,
        longest_interpolated_gap_s=gaps,
        side=side,
        smoothing=smoothing,
    )
    return save_motion(output, model, data, root, time, q, report)


def save_motion(output: Path, model, data, root, time, q, report: dict) -> dict:
    """Regenerate 22-joint velocities and 26-body world states compatible with qyro_rl_mjlab MotionLoader."""
    output.mkdir(parents=True, exist_ok=True)
    joints = report["joint_names"]
    limits = np.array(report["limits_rad"], dtype=float)
    if not np.isfinite(q).all() or np.any(q < limits[:, 0] - 1e-6) or np.any(q > limits[:, 1] + 1e-6):
        raise ValueError("A reference joint is outside the configured Prime 1 joint limits.")
    addresses = np.array([model.joint(n).qposadr.item() for n in joints])
    dofs = np.array([model.joint(n).dofadr.item() for n in joints])
    # All 26 non-world bodies (indices 1..26: pelvis .. head_link), matching qyro_rl_mjlab csv_to_npz.py
    ids = np.arange(1, model.nbody, dtype=int)
    bodies = [model.body(int(i)).name for i in ids]
    hand_side = "right" if report.get("side") in ("right", "both", None) else "left"
    hand = model.body(hand_side + "_wrist_yaw_link").id

    moving_root = root.ndim == 2
    if moving_root:
        if root.shape != (len(time), 7) or not np.isfinite(root).all():
            raise ValueError("Expected one finite root pose per motion frame.")
        root_rot = Rotation.from_quat(root[:, 3:7], scalar_first=True)
        roots_linear = np.gradient(root[:, :3], 1 / FPS, axis=0)
        frames = np.arange(len(time))
        prev, next_ = np.maximum(frames - 1, 0), np.minimum(frames + 1, len(time) - 1)
        roots_angular = root_rot.inv().apply(
            (root_rot[next_] * root_rot[prev].inv()).as_rotvec() * (FPS / (next_ - prev))[:, None]
        )
    else:
        data.qpos[:7] = root

    dq = np.gradient(q, 1 / FPS, axis=0)
    pos, quat = np.empty((len(q), len(ids), 3)), np.empty((len(q), len(ids), 4))
    linear, angular = np.empty_like(pos), np.empty_like(pos)
    hand_pos = np.empty((len(q), 3))
    jac = np.empty((3, model.nv))
    rot = np.empty_like(jac)
    for i, angles in enumerate(q):
        if moving_root:
            data.qpos[:7] = root[i]
            data.qvel[:3] = roots_linear[i]
            data.qvel[3:6] = roots_angular[i]
        data.qpos[addresses] = angles
        data.qvel[dofs] = dq[i]
        mj.mj_forward(model, data)
        pos[i], quat[i] = data.xpos[ids], data.xquat[ids]
        hand_pos[i] = data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ [0.055, 0.0, 0.0]
        for j, body in enumerate(ids):
            mj.mj_jacBody(model, data, jac, rot, int(body))
            linear[i, j], angular[i, j] = jac @ data.qvel, rot @ data.qvel
    for i in range(1, len(quat)):
        quat[i, (quat[i] * quat[i - 1]).sum(axis=-1) < 0] *= -1

    fields = dict(
        joint_pos=q,
        joint_vel=dq,
        body_pos_w=pos,
        body_quat_w=quat,
        body_lin_vel_w=linear,
        body_ang_vel_w=angular,
    )
    if not all(np.isfinite(values).all() for values in fields.values()):
        raise ValueError("Robot trajectory contains non-finite values.")
    np.savez_compressed(
        output / "motion.npz",
        **{k: v.astype(np.float32) for k, v in fields.items()},
        fps=np.array([FPS], np.float64),
        joint_names=joints,
        body_names=bodies,
        quaternion_order="wxyz",
        time_s=time,
        root_qpos_wxyz=root,
    )
    report.update({key: value.tolist() for key, value in fields.items()})
    report.update(
        body_names=bodies,
        hand_pos_m=hand_pos.tolist(),
        fields={key: list(value.shape) for key, value in fields.items()},
    )
    (output / "motion.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    return report


def edit_motion(source: Path, output: Path, joint: str, start_s: float, end_s: float, degrees: float) -> dict:
    """Add a smooth joint-angle offset within the selected frame interval."""
    report = json.loads((source / "motion.json").read_text(encoding="utf-8"))
    time = np.array(report["time_s"], dtype=float)
    if joint not in report["joint_names"]:
        raise ValueError("Choose a joint from the Prime 1 graph selector.")
    if not 0 <= start_s < end_s <= time[-1] + 1e-8:
        raise ValueError("Choose a start and end within the motion, with start before end.")
    if not np.isfinite(degrees) or abs(degrees) > 90 or degrees == 0:
        raise ValueError("Enter a nonzero angle between −90° and +90°.")
    first = round(start_s * FPS)
    last = min(round(end_s * FPS), len(time) - 1)
    if last - first < 3:
        raise ValueError("Choose an interval of at least 0.06 s.")
    index = report["joint_names"].index(joint)
    q = np.array(report["joint_pos"], dtype=float)
    low, high = report["limits_rad"][index]
    window = np.sin(np.pi * np.arange(1, last - first) / (last - first)) ** 2
    window /= window.max()
    interior = q[first + 1:last, index]
    room = high - interior if degrees > 0 else interior - low
    bound = max(0.0, float(np.min(room / window)))
    if bound < 1e-8:
        raise ValueError("This joint has no room in that direction over the selected interval.")
    offset = np.copysign(min(abs(np.deg2rad(degrees)), bound), degrees)
    interior += offset * window
    report.setdefault("edits", []).append(
        dict(
            joint=joint,
            start_s=float(time[first]),
            end_s=float(time[last]),
            requested_deg=degrees,
            applied_deg=float(np.rad2deg(offset)),
        )
    )
    with np.load(source / "motion.npz", allow_pickle=False) as motion:
        root = motion["root_qpos_wxyz"]
    model = mj.MjModel.from_xml_path(str(MODEL_XML))
    return save_motion(output, model, mj.MjData(model), root, time, q, report)


def preview(npz_path: Path, destination: Path) -> None:
    """Render numeric qpos on Prime 1 (q1_v3_mc.xml) in MuJoCo using forward kinematics."""
    model = mj.MjModel.from_xml_path(str(MODEL_XML))
    with np.load(npz_path, allow_pickle=False) as motion:
        q = motion["joint_pos"]
        names = motion["joint_names"].tolist() if "joint_names" in motion else json.loads(
            CONFIG_JSON.read_text(encoding="utf-8")
        )["joint_names"]
        if "root_qpos_wxyz" in motion:
            root = motion["root_qpos_wxyz"]
        else:
            root = np.concatenate([motion["body_pos_w"][:, 0], motion["body_quat_w"][:, 0]], axis=-1)
    data = mj.MjData(model)
    if root.ndim == 1:
        data.qpos[:7] = root
    addresses = [model.joint(name).qposadr.item() for name in names]
    camera = mj.MjvCamera()
    camera.lookat[:] = [0.0, 0.0, 0.48]
    camera.azimuth, camera.elevation, camera.distance = 162, -6, 1.45
    width, height = 480, 480
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoder = imageio_ffmpeg.write_frames(
        str(destination), (width, height), fps=25, codec="libx264",
        output_params=["-movflags", "+faststart"],
    )
    with mj.Renderer(model, height=height, width=width) as renderer:
        try:
            encoder.send(None)
            for frame in range(0, len(q), 2):
                if root.ndim == 2:
                    data.qpos[:7] = root[frame]
                data.qpos[addresses] = q[frame]
                mj.mj_forward(model, data)
                renderer.update_scene(data, camera)
                encoder.send(renderer.render())
        finally:
            encoder.close()
    if not destination.is_file() or destination.stat().st_size < 1000:
        raise RuntimeError("MuJoCo preview was not encoded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    track = commands.add_parser("track")
    track.add_argument("video", type=Path)
    track.add_argument("output", type=Path)
    track.add_argument("--tracker", choices=("mediapipe", "apple"), default="mediapipe")
    fit = commands.add_parser("retarget")
    fit.add_argument("pose", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--side", choices=("left", "right", "both"), default="right")
    fit.add_argument("--smoothing", type=float, default=2.0)
    render = commands.add_parser("preview")
    render.add_argument("motion", type=Path)
    render.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "track":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        extract(args.video, args.output, args.output.with_suffix(".preview.mp4"), args.tracker)
    elif args.command == "retarget":
        result = retarget(args.pose, args.output, args.side, args.smoothing)
        print(result["fields"])
    else:
        preview(args.motion, args.output)
