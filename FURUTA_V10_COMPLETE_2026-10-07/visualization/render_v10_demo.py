"""Render the final V10 SAC policy as an animated MuJoCo demonstration."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from view_v10_policy import (
    DEFAULT_CHECKPOINT,
    ROOT,
    build_visualization_model,
    load_policy,
    reset_viewer_episode,
    resolve,
    synchronize_visualization,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--output", default="artifacts/v10_mujoco_demo.webp")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--initial-hold", type=float, default=1.0)
    parser.add_argument("--final-hold", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=203849133)
    args = parser.parse_args()
    if min(args.fps, args.width, args.height) <= 0:
        raise ValueError("fps, width, and height must be positive")

    checkpoint_path = resolve(args.checkpoint)
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    if output_path.suffix.lower() not in {".webp", ".gif"}:
        raise ValueError("Output must end in .webp or .gif")

    checkpoint, config, env, agent = load_policy(checkpoint_path)
    visual_model, visual_data = build_visualization_model(env)
    renderer = mujoco.Renderer(
        visual_model, height=args.height, width=args.width
    )
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(visual_model, camera)
    camera.lookat[:] = [0.10, 0.0, 0.40]
    camera.distance = 0.95
    camera.azimuth = 135.0
    camera.elevation = -18.0

    state, _ = reset_viewer_episode(env, args.seed)
    frames = []
    next_frame_time = 0.0
    frame_period = 1.0 / args.fps

    def capture(info, status):
        synchronize_visualization(env, visual_model, visual_data)
        renderer.update_scene(visual_data, camera=camera)
        image = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(image)
        if info is None:
            lines = [
                "Furuta V10 SAC | final step 240,000",
                "Pendulum downward | theta centered",
                "V8 validated dynamics | centered reward",
                "Training envelope | theta +/-170 deg",
                status,
            ]
            stable = False
        else:
            theta, _, theta_dot, alpha_dot = info["physical_state"]
            lines = [
                f"Furuta V10 SAC | t = {info['time']:5.2f} s",
                f"theta = {np.rad2deg(theta):7.2f} deg",
                f"alpha error = {np.rad2deg(info['alpha_error']):7.2f} deg",
                f"theta velocity = {np.rad2deg(theta_dot):7.1f} deg/s",
                f"alpha velocity = {np.rad2deg(alpha_dot):7.1f} deg/s",
                f"requested = {info['requested_pwm']:7.1f} PWM",
                f"applied = {info['applied_pwm']:7.1f} PWM",
                status,
            ]
            stable = bool(info["is_stable"])
        panel_width = min(args.width - 20, 360)
        panel_height = 18 + 20 * len(lines)
        draw.rounded_rectangle(
            (10, 10, panel_width, panel_height),
            radius=8,
            fill=(8, 13, 19),
        )
        color = (95, 245, 145) if stable else (250, 215, 85)
        for index, line in enumerate(lines):
            draw.text((20, 18 + 20 * index), line, fill=color)
        frames.append(image)

    try:
        for _ in range(max(1, round(args.initial_hold * args.fps))):
            capture(None, "READY")

        terminated = truncated = False
        info = None
        while not (terminated or truncated):
            action = agent.select_action(state, evaluate=True)
            state, _, terminated, truncated, info = env.step(action)
            if info["time"] + 1e-12 >= next_frame_time:
                status = (
                    "STABLE BALANCE"
                    if info["is_stable"]
                    else "SWING-UP / CAPTURE"
                )
                capture(info, status)
                next_frame_time += frame_period

        if info is None:
            raise RuntimeError("Simulation produced no steps")
        for _ in range(max(0, round(args.final_hold * args.fps))):
            capture(info, "EPISODE COMPLETE")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_options = {
            "save_all": True,
            "append_images": frames[1:],
            "duration": round(1000.0 / args.fps),
            "loop": 0,
        }
        if output_path.suffix.lower() == ".webp":
            save_options.update({"quality": 82, "method": 6})
        frames[0].save(output_path, **save_options)

        metrics = info["episode_metrics"]
        result = {
            "checkpoint": str(checkpoint_path),
            "checkpoint_step": int(checkpoint["global_step"]),
            "output": str(output_path.resolve()),
            "frames": len(frames),
            "fps": args.fps,
            "swing_up_success": bool(metrics["swing_up_success"]),
            "swing_up_time_s": metrics["swing_up_time"],
            "balance_time_s": metrics["balance_time"],
            "max_abs_theta_deg": float(
                np.rad2deg(metrics["max_abs_theta"])
            ),
            "theta_limit_reached": bool(info["theta_limit_reached"]),
        }
        output_path.with_suffix(".json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        print(json.dumps(result, indent=2))
    finally:
        renderer.close()
        env.close()


if __name__ == "__main__":
    main()

