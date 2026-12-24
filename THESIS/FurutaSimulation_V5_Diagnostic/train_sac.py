"""Train SAC on the frozen V2 Furuta model with reproducible artifacts."""

import argparse
import json
from pathlib import Path
import random
from statistics import mean
from datetime import datetime

import numpy as np
import torch

from replay_buffer import ReplayBuffer
from training_utils import (
    ROOT,
    append_csv,
    build_agent,
    build_env,
    evaluate_policy,
    load_config,
    plot_progress,
    set_global_seeds,
)


EPISODE_FIELDS = [
    "global_step",
    "episode",
    "initialization_mode",
    "episode_steps",
    "termination_reason",
    "swing_up_success",
    "swing_up_time_s",
    "stabilization_time_s",
    "balance_time_s",
    "theta_guard_activation_pct",
    "theta_guard_reached",
    "max_abs_theta_deg",
    "closest_approach_deg",
    "mean_abs_requested_action",
    "cumulative_reward",
]


def save_checkpoint(path, agent, replay_buffer, config, global_step, episode):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "config": config,
        "global_step": int(global_step),
        "episode": int(episode),
        "agent": agent.state_dict(),
        "replay_buffer": replay_buffer.state_dict(),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["torch_cuda_rng_state"] = torch.cuda.get_rng_state_all()
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, agent, replay_buffer):
    checkpoint = torch.load(path, map_location=agent.device, weights_only=False)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    agent.load_state_dict(checkpoint["agent"])
    replay_buffer.load_state_dict(checkpoint["replay_buffer"])
    random.setstate(checkpoint["python_rng_state"])
    np.random.set_state(checkpoint["numpy_rng_state"])
    torch.set_rng_state(checkpoint["torch_rng_state"])
    if torch.cuda.is_available() and "torch_cuda_rng_state" in checkpoint:
        torch.cuda.set_rng_state_all(checkpoint["torch_cuda_rng_state"])
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/sac_validated_v2.json", help="Training JSON"
    )
    parser.add_argument("--output", help="Run directory; default is training_runs/<name>_<time>")
    parser.add_argument("--resume", help="Checkpoint to resume; its saved config is used")
    args = parser.parse_args()

    config = load_config(args.config)
    resume_checkpoint = None
    if args.resume:
        resume_checkpoint = torch.load(
            args.resume, map_location="cpu", weights_only=False
        )
        config = resume_checkpoint["config"]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output:
        output_dir = Path(args.output)
        if not output_dir.is_absolute():
            output_dir = ROOT / output_dir
    elif args.resume:
        checkpoint_path = Path(args.resume).resolve()
        output_dir = checkpoint_path.parent.parent
    else:
        output_dir = ROOT / "training_runs" / f"{config['run_name']}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints").mkdir(exist_ok=True)
    (output_dir / "evaluations").mkdir(exist_ok=True)
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    seed = int(config["seed"])
    set_global_seeds(seed)
    env = build_env(config)
    agent = build_agent(env, config)
    training = config["training"]
    replay_buffer = ReplayBuffer(int(training["replay_capacity"]), seed=seed + 1)
    random_action_rng = np.random.default_rng(seed + 2)
    start_step = 0
    episode = 0
    if args.resume:
        checkpoint = load_checkpoint(args.resume, agent, replay_buffer)
        start_step = int(checkpoint["global_step"])
        episode = int(checkpoint["episode"])

    total_steps = int(training["total_steps"])
    if start_step >= total_steps:
        raise ValueError(
            f"Checkpoint step {start_step} already reaches total_steps={total_steps}"
        )
    print(f"Run directory: {output_dir}")
    print(f"Device: {agent.device}")
    print(f"Steps: {start_step} -> {total_steps}")
    print(
        "Environment: validated V2, "
        f"theta limit +/-{config['environment']['theta_limit_deg']} deg"
    )

    episodes_csv = output_dir / "training_episodes.csv"
    evaluations_csv = output_dir / "evaluation_history.csv"
    diagnostic_evaluations_csv = output_dir / "diagnostic_evaluation_history.csv"
    state, reset_info = env.reset(
        seed=seed + episode,
        options={"training_progress": start_step / total_steps},
    )
    initialization_mode = reset_info["initialization_mode"]
    episode += 1
    episode_steps = 0
    recent_losses = []

    for global_step in range(start_step + 1, total_steps + 1):
        if global_step <= int(training["warmup_steps"]):
            action = random_action_rng.uniform(
                env.action_space.low, env.action_space.high
            ).astype(np.float32)
        else:
            action = agent.select_action(state, evaluate=False)

        next_state, reward, terminated, truncated, info = env.step(action)
        if not np.all(np.isfinite(next_state)) or not np.isfinite(reward):
            raise FloatingPointError(f"Non-finite transition at step {global_step}")

        applied_action = np.array([info["applied_action"]], dtype=np.float32)
        replay_buffer.add(
            state, applied_action, reward, next_state, bool(terminated)
        )
        state = next_state
        episode_steps += 1

        if (
            global_step >= int(training["update_after"])
            and len(replay_buffer) >= int(training["batch_size"])
        ):
            for _ in range(int(training["updates_per_step"])):
                losses = agent.update(replay_buffer, int(training["batch_size"]))
                if not all(np.isfinite(value) for value in losses.values()):
                    raise FloatingPointError(
                        f"Non-finite SAC update at step {global_step}: {losses}"
                    )
                recent_losses.append(losses)

        if terminated or truncated:
            metrics = info["episode_metrics"]
            append_csv(
                episodes_csv,
                {
                    "global_step": global_step,
                    "episode": episode,
                    "initialization_mode": initialization_mode,
                    "episode_steps": episode_steps,
                    "termination_reason": "theta_limit" if terminated else "time_limit",
                    "swing_up_success": metrics["swing_up_success"],
                    "swing_up_time_s": metrics["swing_up_time"],
                    "stabilization_time_s": metrics["stabilization_time"],
                    "balance_time_s": metrics["balance_time"],
                    "theta_guard_activation_pct": (
                        100.0 * metrics["theta_guard_steps"] / episode_steps
                    ),
                    "theta_guard_reached": metrics["theta_guard_reached"],
                    "max_abs_theta_deg": float(
                        np.rad2deg(metrics["max_abs_theta"])
                    ),
                    "closest_approach_deg": float(
                        np.rad2deg(metrics["min_abs_alpha_error"])
                    ),
                    "mean_abs_requested_action": metrics[
                        "mean_abs_requested_action"
                    ],
                    "cumulative_reward": metrics["cumulative_reward"],
                },
                EPISODE_FIELDS,
            )
            state, reset_info = env.reset(
                seed=seed + episode,
                options={"training_progress": global_step / total_steps},
            )
            initialization_mode = reset_info["initialization_mode"]
            episode += 1
            episode_steps = 0

        if global_step % int(training["log_interval"]) == 0:
            if recent_losses:
                loss_text = ", ".join(
                    f"{name}={mean(item[name] for item in recent_losses):.4g}"
                    for name in recent_losses[-1]
                )
            else:
                loss_text = "updates=pending"
            print(
                f"step={global_step} episode={episode} buffer={len(replay_buffer)} "
                f"{loss_text}",
                flush=True,
            )
            recent_losses.clear()

        if global_step % int(training["eval_interval"]) == 0:
            summary = evaluate_policy(
                agent,
                config,
                int(training["eval_episodes"]),
                seed_base=seed + 1_000_000 + global_step,
                output_dir=output_dir / "evaluations",
                label=f"step_{global_step:09d}",
            )
            append_csv(
                evaluations_csv,
                {"global_step": global_step, **summary},
            )
            for diagnostic_mode in training.get("diagnostic_eval_modes", []):
                if diagnostic_mode == "downward":
                    continue
                diagnostic_summary = evaluate_policy(
                    agent,
                    config,
                    int(training["eval_episodes"]),
                    seed_base=seed + 1_500_000 + global_step,
                    output_dir=output_dir / "evaluations",
                    label=f"diagnostic_{diagnostic_mode}_step_{global_step:09d}",
                    initialization_mode=diagnostic_mode,
                )
                append_csv(
                    diagnostic_evaluations_csv,
                    {"global_step": global_step, **diagnostic_summary},
                )
            plot_progress(
                episodes_csv,
                evaluations_csv,
                output_dir / "training_progress.png",
            )
            print("Evaluation:", json.dumps(summary, sort_keys=True), flush=True)

        if global_step % int(training["checkpoint_interval"]) == 0:
            checkpoint_path = (
                output_dir / "checkpoints" / f"step_{global_step:09d}.pt"
            )
            save_checkpoint(
                checkpoint_path,
                agent,
                replay_buffer,
                config,
                global_step,
                episode,
            )
            save_checkpoint(
                output_dir / "checkpoints" / "latest.pt",
                agent,
                replay_buffer,
                config,
                global_step,
                episode,
            )

    final_summary = evaluate_policy(
        agent,
        config,
        int(training["eval_episodes"]),
        seed_base=seed + 2_000_000 + total_steps,
        output_dir=output_dir / "evaluations",
        label=f"final_step_{total_steps:09d}",
    )
    for diagnostic_mode in training.get("diagnostic_eval_modes", []):
        if diagnostic_mode == "downward":
            continue
        diagnostic_summary = evaluate_policy(
            agent,
            config,
            int(training["eval_episodes"]),
            seed_base=seed + 2_500_000 + total_steps,
            output_dir=output_dir / "evaluations",
            label=f"diagnostic_{diagnostic_mode}_final_{total_steps:09d}",
            initialization_mode=diagnostic_mode,
        )
        append_csv(
            diagnostic_evaluations_csv,
            {"global_step": total_steps, **diagnostic_summary},
        )
    if total_steps % int(training["eval_interval"]) != 0:
        append_csv(evaluations_csv, {"global_step": total_steps, **final_summary})
    save_checkpoint(
        output_dir / "checkpoints" / "latest.pt",
        agent,
        replay_buffer,
        config,
        total_steps,
        episode,
    )
    plot_progress(
        episodes_csv, evaluations_csv, output_dir / "training_progress.png"
    )
    (output_dir / "final_summary.json").write_text(
        json.dumps(final_summary, indent=2), encoding="utf-8"
    )
    print("Training complete.")
    print(json.dumps(final_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
