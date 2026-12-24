"""Show the selected V8 swing-up policy in the interactive MuJoCo viewer."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from training_utils import build_agent, build_env


ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = (
    ROOT
    / "training_runs"
    / "v8_cem_seeded_20260913"
    / "checkpoints"
    / "step_000260000.pt"
)
VIEWER_MODEL_PATH = ROOT / "models" / "furuta_v8_viewer.xml"
INITIAL_POSE_HOLD_SECONDS = 1.5


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_policy(checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    config = checkpoint["config"]
    env = build_env(config)
    agent = build_agent(env, config)
    agent.load_state_dict(checkpoint["agent"])
    return checkpoint, config, env, agent


def build_visualization_model(env):
    """Build a clear visual twin and synchronize it with the physics state."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(VIEWER_MODEL_PATH))
    data = mujoco.MjData(model)
    synchronize_visualization(env, model, data)
    return model, data


def synchronize_visualization(env, model, data):
    import mujoco

    data.qpos[:] = env.data.qpos
    data.qvel[:] = env.data.qvel
    data.time = env.data.time
    mujoco.mj_forward(model, data)


def reset_viewer_episode(env, seed):
    """Start the demonstration exactly aligned and physically downward."""
    import mujoco

    _, reset_info = env.reset(
        seed=seed,
        options={"initialization_mode": "downward"},
    )
    env.data.qpos[0] = 0.0
    env.data.qpos[1] = 2.0 * np.pi
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    state = env.get_state()
    reset_info["physical_state"] = env.get_physical_state().copy()
    return state, reset_info


def run_windows_renderer(
    checkpoint_path, speed, repeat, episodes, hold_seconds, seed
):
    """Live fallback for PCs where Windows blocks mujoco.viewer._simulate."""
    import tkinter as tk
    from tkinter import TclError

    import mujoco
    from PIL import Image, ImageDraw, ImageTk

    checkpoint, config, env, agent = load_policy(checkpoint_path)
    visual_model, visual_data = build_visualization_model(env)

    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(visual_model, camera)
    camera.lookat[:] = [0.10, 0.0, 0.40]
    camera.distance = 0.95
    camera.azimuth = 135.0
    camera.elevation = -18.0

    root = tk.Tk()
    root.title("Furuta V8 SAC - Downward Swing-Up and Stabilization")
    root.configure(bg="#101418")
    image_label = tk.Label(root, bg="black", bd=0)
    image_label.pack(padx=8, pady=(8, 0))
    footer = tk.Label(
        root,
        text=(
            "Alpha convention: 0 deg upright, 180 deg downward  |  "
            "Close this window to stop"
        ),
        fg="#d8e0e8",
        bg="#101418",
        font=("Segoe UI", 10),
        pady=8,
    )
    footer.pack(fill="x")

    running = True

    def close_window():
        nonlocal running
        running = False
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close_window)
    renderer = mujoco.Renderer(visual_model, height=540, width=720)

    def show_frame(info, episode_number):
        nonlocal running
        if not running:
            return
        synchronize_visualization(env, visual_model, visual_data)
        renderer.update_scene(visual_data, camera=camera)
        image = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(image)
        if info is None:
            lines = [f"Episode {episode_number}", "Reset: pendulum downward"]
            stable = False
        else:
            theta, alpha, theta_dot, alpha_dot = info["physical_state"]
            alpha_deg = float(np.mod(np.rad2deg(alpha), 360.0))
            lines = [
                f"Episode {episode_number}    t = {info['time']:5.2f} s",
                f"theta = {np.rad2deg(theta):7.2f} deg",
                f"alpha = {alpha_deg:7.2f} deg",
                f"theta velocity = {np.rad2deg(theta_dot):7.1f} deg/s",
                f"alpha velocity = {np.rad2deg(alpha_dot):7.1f} deg/s",
                f"command = {info['requested_pwm']:7.1f} PWM",
                "STABILIZED" if info["is_stable"] else "Swing-up / capture",
            ]
            stable = bool(info["is_stable"])
        panel_height = 18 + 19 * len(lines)
        draw.rounded_rectangle(
            (10, 10, 285, panel_height), radius=8, fill=(10, 15, 20)
        )
        color = (90, 235, 135) if stable else (245, 220, 100)
        for index, line in enumerate(lines):
            draw.text((20, 18 + 19 * index), line, fill=color)
        photo = ImageTk.PhotoImage(image)
        image_label.configure(image=photo)
        image_label.image = photo
        try:
            root.update_idletasks()
            root.update()
        except TclError:
            running = False

    completed = 0
    print(f"Loaded checkpoint step {checkpoint['global_step']}")
    print("Windows-compatible MuJoCo renderer active.")
    print("Close the visualization window to stop.")

    try:
        while running and (repeat or completed < episodes):
            state, _ = reset_viewer_episode(env, seed + completed)
            show_frame(None, completed + 1)
            start_hold = time.perf_counter()
            while (
                running
                and time.perf_counter() - start_hold < INITIAL_POSE_HOLD_SECONDS
            ):
                show_frame(None, completed + 1)
                time.sleep(0.05)
            terminated = truncated = False
            last_report_second = -1
            info = None

            while running and not (terminated or truncated):
                frame_started = time.perf_counter()
                action = agent.select_action(state, evaluate=True)
                state, _, terminated, truncated, info = env.step(action)
                show_frame(info, completed + 1)

                report_second = int(info["time"])
                if report_second != last_report_second:
                    theta, _, _, _ = info["physical_state"]
                    print(
                        f"t={info['time']:4.1f}s  "
                        f"theta={np.rad2deg(theta):7.2f}deg  "
                        f"alpha_error={np.rad2deg(info['alpha_error']):7.2f}deg  "
                        f"PWM={info['requested_pwm']:7.1f}  "
                        f"stable={info['is_stable']}",
                        flush=True,
                    )
                    last_report_second = report_second

                remaining = env.control_dt / speed - (
                    time.perf_counter() - frame_started
                )
                if remaining > 0.0:
                    time.sleep(remaining)

            if not running or info is None:
                break
            completed += 1
            metrics = info["episode_metrics"]
            print(json.dumps({
                "episode": completed,
                "swing_up_success": metrics["swing_up_success"],
                "swing_up_time_s": metrics["swing_up_time"],
                "stabilization_time_s": metrics["stabilization_time"],
                "balance_time_s": metrics["balance_time"],
                "max_abs_theta_deg": float(
                    np.rad2deg(metrics["max_abs_theta"])
                ),
                "theta_limit_reached": bool(info["theta_limit_reached"]),
            }, indent=2), flush=True)

            hold_started = time.perf_counter()
            while running and time.perf_counter() - hold_started < hold_seconds:
                show_frame(info, completed)
                time.sleep(0.05)
    finally:
        renderer.close()
        env.close()
        if running:
            root.destroy()


def check_only(checkpoint_path):
    checkpoint, config, env, agent = load_policy(checkpoint_path)
    try:
        state, reset_info = env.reset(
            seed=int(config["seed"]) + 4_000_000,
            options={"initialization_mode": "downward"},
        )
        action = agent.select_action(state, evaluate=True)
        _, reward, terminated, truncated, info = env.step(action)
        print(json.dumps({
            "checkpoint": str(checkpoint_path),
            "checkpoint_step": int(checkpoint["global_step"]),
            "model": config["model"],
            "observation_shape": list(state.shape),
            "initialization_mode": reset_info["initialization_mode"],
            "first_action": float(action[0]),
            "first_requested_pwm": float(info["requested_pwm"]),
            "first_reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        }, indent=2))
    finally:
        env.close()


def run_viewer(checkpoint_path, speed, repeat, episodes, hold_seconds, seed):
    try:
        import mujoco.viewer
    except ImportError as error:
        print(
            "Windows blocked MuJoCo's native viewer DLL; switching to the "
            "MuJoCo renderer window.",
            flush=True,
        )
        return run_windows_renderer(
            checkpoint_path, speed, repeat, episodes, hold_seconds, seed
        )

    checkpoint, config, env, agent = load_policy(checkpoint_path)
    visual_model, visual_data = build_visualization_model(env)
    completed = 0
    print(f"Loaded checkpoint step {checkpoint['global_step']}")
    print("Downward swing-up will replay in real time.")
    print("Close the MuJoCo window to stop.")

    try:
        reset_viewer_episode(env, seed)
        with mujoco.viewer.launch_passive(
            visual_model,
            visual_data,
            show_left_ui=False,
            show_right_ui=False,
        ) as viewer:
            viewer.cam.lookat[:] = np.array([0.10, 0.0, 0.40])
            viewer.cam.distance = 0.95
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -18.0

            while viewer.is_running() and (repeat or completed < episodes):
                state, _ = reset_viewer_episode(env, seed + completed)
                synchronize_visualization(env, visual_model, visual_data)
                viewer.sync()
                start_hold = time.perf_counter()
                while (
                    viewer.is_running()
                    and time.perf_counter() - start_hold
                    < INITIAL_POSE_HOLD_SECONDS
                ):
                    viewer.sync()
                    time.sleep(0.05)
                terminated = truncated = False
                last_report_second = -1
                info = None

                while viewer.is_running() and not (terminated or truncated):
                    frame_started = time.perf_counter()
                    action = agent.select_action(state, evaluate=True)
                    with viewer.lock():
                        state, _, terminated, truncated, info = env.step(action)
                        synchronize_visualization(
                            env, visual_model, visual_data
                        )
                    viewer.sync()

                    report_second = int(info["time"])
                    if report_second != last_report_second:
                        theta, _, _, _ = info["physical_state"]
                        print(
                            f"t={info['time']:4.1f}s  "
                            f"theta={np.rad2deg(theta):7.2f}deg  "
                            f"alpha_error={np.rad2deg(info['alpha_error']):7.2f}deg  "
                            f"PWM={info['requested_pwm']:7.1f}  "
                            f"stable={info['is_stable']}",
                            flush=True,
                        )
                        last_report_second = report_second

                    remaining = env.control_dt / speed - (
                        time.perf_counter() - frame_started
                    )
                    if remaining > 0.0:
                        time.sleep(remaining)

                if not viewer.is_running() or info is None:
                    break
                completed += 1
                metrics = info["episode_metrics"]
                print(json.dumps({
                    "episode": completed,
                    "swing_up_success": metrics["swing_up_success"],
                    "swing_up_time_s": metrics["swing_up_time"],
                    "stabilization_time_s": metrics["stabilization_time"],
                    "balance_time_s": metrics["balance_time"],
                    "max_abs_theta_deg": float(
                        np.rad2deg(metrics["max_abs_theta"])
                    ),
                    "theta_limit_reached": bool(info["theta_limit_reached"]),
                }, indent=2), flush=True)

                hold_started = time.perf_counter()
                while (
                    viewer.is_running()
                    and time.perf_counter() - hold_started < hold_seconds
                ):
                    viewer.sync()
                    time.sleep(0.05)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--hold-seconds", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=206609132)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.speed <= 0.0 or args.episodes <= 0 or args.hold_seconds < 0.0:
        raise ValueError("speed and episodes must be positive; hold must be nonnegative")
    checkpoint_path = resolve(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    if args.check:
        check_only(checkpoint_path)
    else:
        run_viewer(
            checkpoint_path,
            args.speed,
            args.repeat,
            args.episodes,
            args.hold_seconds,
            args.seed,
        )


if __name__ == "__main__":
    main()
