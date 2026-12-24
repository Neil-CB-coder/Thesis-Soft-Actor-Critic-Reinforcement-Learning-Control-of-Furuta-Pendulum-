"""Shared construction, evaluation, logging, and plotting for SAC training."""

import csv
import json
import math
import os
from pathlib import Path
import random

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib")
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from furuta_env import FurutaEnv
from sac_agent import SACAgent


ROOT = Path(__file__).resolve().parent


def load_config(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"run_name", "seed", "model", "environment", "agent", "training"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"Missing configuration keys: {sorted(missing)}")
    supported_models = {"v18_observation_aware_unweighted"}
    if config["model"] not in supported_models:
        raise ValueError(
            f"model must be one of {sorted(supported_models)}"
        )

    training = config["training"]
    for name in (
        "total_steps",
        "replay_capacity",
        "batch_size",
        "warmup_steps",
        "update_after",
        "updates_per_step",
        "eval_interval",
        "eval_episodes",
        "checkpoint_interval",
        "log_interval",
    ):
        if int(training[name]) <= 0:
            raise ValueError(f"training.{name} must be positive")
    if int(training["batch_size"]) > int(training["replay_capacity"]):
        raise ValueError("batch_size cannot exceed replay_capacity")
    mirror_replay_probability = float(
        training.get("mirror_replay_probability", 0.0)
    )
    if not 0.0 <= mirror_replay_probability <= 1.0:
        raise ValueError(
            "training.mirror_replay_probability must be in [0, 1]"
        )
    return config


def set_global_seeds(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_env(config, evaluation=False):
    env_config = config["environment"]
    constructor = {
        "v18_observation_aware_unweighted": FurutaEnv.v18_observation_aware,
    }[config["model"]]
    return constructor(
        max_episode_time=float(env_config["episode_time_s"]),
        theta_limit=np.deg2rad(float(env_config["theta_limit_deg"])),
        reward_weights=env_config["reward_weights"],
        theta_limit_penalty=float(env_config["theta_limit_penalty"]),
        theta_guard=(
            np.deg2rad(float(env_config["theta_guard_deg"]))
            if "theta_guard_deg" in env_config
            else None
        ),
        theta_guard_penalty_weight=float(
            env_config.get("theta_guard_penalty_weight", 0.0)
        ),
        theta_velocity_scale=np.deg2rad(
            float(env_config.get("theta_velocity_scale_deg_s", 400.0))
        ),
        alpha_velocity_scale=np.deg2rad(
            float(env_config.get("alpha_velocity_scale_deg_s", 800.0))
        ),
        observation_theta_scale=np.deg2rad(
            float(
                env_config.get(
                    "observation_theta_scale_deg",
                    env_config["theta_limit_deg"],
                )
            )
        ),
        initialization=env_config.get("initialization"),
        domain_randomization=(
            None if evaluation else env_config.get("domain_randomization")
        ),
        command_delay_steps=int(
            env_config.get("nominal_command_delay_steps", 0)
        ),
        command_queue_observation_steps=int(
            env_config.get("command_queue_observation_steps", 0)
        ),
        encoder_counts_per_revolution=int(
            env_config["encoder_counts_per_revolution"]
        ),
        velocity_filter_cutoff_hz=float(
            env_config["velocity_filter_cutoff_hz"]
        ),
        capture_angle=np.deg2rad(
            float(env_config.get("capture_angle_deg", 45.0))
        ),
        capture_loss_angle=np.deg2rad(
            float(env_config.get("capture_loss_angle_deg", 30.0))
        ),
        stable_theta_limit=(
            np.deg2rad(float(env_config["stable_theta_limit_deg"]))
            if "stable_theta_limit_deg" in env_config
            else None
        ),
        stable_theta_dot=(
            np.deg2rad(float(env_config["stable_theta_dot_deg_s"]))
            if "stable_theta_dot_deg_s" in env_config
            else None
        ),
        frame_skip=int(env_config.get("frame_skip", 5)),
    )


def build_agent(env, config):
    agent_config = config["agent"]
    return SACAgent(
        state_dim=int(env.observation_space.shape[0]),
        action_dim=int(env.action_space.shape[0]),
        action_low=env.action_space.low,
        action_high=env.action_space.high,
        hidden_dim=int(agent_config["hidden_dim"]),
        learning_rate=float(agent_config["learning_rate"]),
        actor_learning_rate=float(
            agent_config.get("actor_learning_rate", agent_config["learning_rate"])
        ),
        critic_learning_rate=float(
            agent_config.get("critic_learning_rate", agent_config["learning_rate"])
        ),
        gamma=float(agent_config["gamma"]),
        tau=float(agent_config["tau"]),
        alpha_learning_rate=float(agent_config["alpha_learning_rate"]),
        actor_q_scale=float(agent_config.get("actor_q_scale", 1.0)),
        actor_sac_weight=float(agent_config.get("actor_sac_weight", 1.0)),
        actor_anchor_weight=float(agent_config.get("actor_anchor_weight", 0.0)),
        actor_anchor_max_mse=agent_config.get("actor_anchor_max_mse"),
        actor_anchor_upright_weight=agent_config.get(
            "actor_anchor_upright_weight"
        ),
        actor_anchor_swing_weight=agent_config.get("actor_anchor_swing_weight"),
        actor_anchor_upright_angle_deg=float(
            agent_config.get("actor_anchor_upright_angle_deg", 30.0)
        ),
        actor_symmetry_weight=float(
            agent_config.get("actor_symmetry_weight", 0.0)
        ),
        actor_symmetry_upright_angle_deg=float(
            agent_config.get("actor_symmetry_upright_angle_deg", 30.0)
        ),
        actor_centering_weight=float(
            agent_config.get("actor_centering_weight", 0.0)
        ),
        actor_centering_upright_angle_deg=float(
            agent_config.get("actor_centering_upright_angle_deg", 20.0)
        ),
        actor_centering_theta_min_normalized=float(
            agent_config.get("actor_centering_theta_min_normalized", 0.03)
        ),
        actor_centering_theta_dot_max_normalized=float(
            agent_config.get(
                "actor_centering_theta_dot_max_normalized", 0.10
            )
        ),
        actor_centering_alpha_dot_max_normalized=float(
            agent_config.get(
                "actor_centering_alpha_dot_max_normalized", 0.10
            )
        ),
        actor_noise_consistency_weight=float(
            agent_config.get("actor_noise_consistency_weight", 0.0)
        ),
        actor_noise_consistency_upright_angle_deg=float(
            agent_config.get(
                "actor_noise_consistency_upright_angle_deg", 30.0
            )
        ),
        actor_noise_theta_std=float(
            agent_config.get("actor_noise_theta_std", 0.0)
        ),
        actor_noise_alpha_rad_std=float(
            agent_config.get("actor_noise_alpha_rad_std", 0.0)
        ),
        actor_noise_theta_dot_std=float(
            agent_config.get("actor_noise_theta_dot_std", 0.0)
        ),
        actor_noise_alpha_dot_std=float(
            agent_config.get("actor_noise_alpha_dot_std", 0.0)
        ),
        actor_center_target_weight=float(
            agent_config.get("actor_center_target_weight", 0.0)
        ),
        actor_center_target_gain=float(
            agent_config.get("actor_center_target_gain", 0.0)
        ),
        actor_action_hold_weight=float(
            agent_config.get("actor_action_hold_weight", 0.0)
        ),
        actor_action_hold_upright_angle_deg=float(
            agent_config.get("actor_action_hold_upright_angle_deg", 30.0)
        ),
        actor_action_hold_theta_dot_max_normalized=float(
            agent_config.get(
                "actor_action_hold_theta_dot_max_normalized", 1.0
            )
        ),
        actor_action_hold_alpha_dot_max_normalized=float(
            agent_config.get(
                "actor_action_hold_alpha_dot_max_normalized", 1.0
            )
        ),
    )


def append_csv(path, row, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(fieldnames or row.keys())
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        return
    fieldnames = list(fieldnames or rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _mean_std(values):
    values = np.asarray([value for value in values if value is not None], dtype=float)
    if values.size == 0:
        return None, None
    return float(np.mean(values)), float(np.std(values, ddof=0))


def evaluate_policy(
    agent,
    config,
    episodes,
    seed_base,
    output_dir,
    label,
    initialization_mode="downward",
):
    """Run deterministic trials and save proposal-aligned metrics and traces."""
    env = build_env(config, evaluation=True)
    output_dir = Path(output_dir)
    episode_rows = []
    step_rows = []

    for episode in range(1, int(episodes) + 1):
        state, reset_info = env.reset(
            seed=int(seed_base) + episode,
            options={"initialization_mode": initialization_mode},
        )
        terminated = truncated = False
        step_number = 0
        episode_step_rows = []
        while not (terminated or truncated):
            action = agent.select_action(state, evaluate=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            theta, alpha, theta_dot, alpha_dot = info["physical_state"]
            step_number += 1
            step_row = {
                    "episode": episode,
                    "step": step_number,
                    "time_s": info["time"],
                    "theta_rad": float(theta),
                    "alpha_rad": float(alpha),
                    "theta_dot_rad_s": float(theta_dot),
                    "alpha_dot_rad_s": float(alpha_dot),
                    "theta_deg": float(np.rad2deg(theta)),
                    "alpha_error_deg": float(np.rad2deg(info["alpha_error"])),
                    "requested_action": info["requested_action"],
                    "applied_action": info["applied_action"],
                    "requested_pwm": info["requested_pwm"],
                    "applied_pwm": info["applied_pwm"],
                    "effective_positive_control": info["effective_positive_control"],
                    "effective_negative_control": info["effective_negative_control"],
                    "reward": reward,
                    **{
                        f"reward_{name}": value
                        for name, value in info["reward_components"].items()
                    },
                    "is_upright": info["is_upright"],
                    "is_stable": info["is_stable"],
                    "capture_event": info["capture_event"],
                    "capture_loss_event": info["capture_loss_event"],
                    "capture_hysteresis_active": info[
                        "capture_hysteresis_active"
                    ],
                    "safety_envelope_activated": info[
                        "safety_envelope_activated"
                    ],
                    "theta_guard_activated": info["theta_guard_activated"],
                    "theta_guard_penalty": info["theta_guard_penalty"],
                }
            step_rows.append(step_row)
            episode_step_rows.append(step_row)
            state = next_state

        metrics = info["episode_metrics"]
        near_upright_rows = [
            row for row in episode_step_rows
            if abs(float(row["alpha_error_deg"])) <= 30.0
        ]
        near_upright_action_deltas = [
            float(current["requested_action"])
            - float(previous["requested_action"])
            for previous, current in zip(
                episode_step_rows, episode_step_rows[1:]
            )
            if (
                abs(float(previous["alpha_error_deg"])) <= 30.0
                and abs(float(current["alpha_error_deg"])) <= 30.0
            )
        ]

        def rms(values):
            values = np.asarray(list(values), dtype=float)
            return (
                float(np.sqrt(np.mean(np.square(values))))
                if values.size
                else None
            )

        episode_rows.append(
            {
                "episode": episode,
                "seed": int(seed_base) + episode,
                "initialization_mode": reset_info["initialization_mode"],
                "steps": step_number,
                "swing_up_success": bool(metrics["swing_up_success"]),
                "swing_up_time_s": metrics["swing_up_time"],
                "stabilization_time_s": metrics["stabilization_time"],
                "balance_time_s": metrics["balance_time"],
                "theta_guard_activation_pct": (
                    100.0 * metrics["theta_guard_steps"] / step_number
                ),
                "theta_guard_reached": bool(metrics["theta_guard_reached"]),
                "max_abs_theta_deg": float(
                    np.rad2deg(metrics["max_abs_theta"])
                ),
                "closest_approach_deg": float(
                    np.rad2deg(metrics["min_abs_alpha_error"])
                ),
                "mean_abs_requested_action": metrics[
                    "mean_abs_requested_action"
                ],
                "near_upright_time_s": len(near_upright_rows) * env.control_dt,
                "near_upright_mean_abs_action": (
                    float(np.mean([
                        abs(float(row["requested_action"]))
                        for row in near_upright_rows
                    ]))
                    if near_upright_rows
                    else None
                ),
                "near_upright_action_delta_rms": rms(
                    near_upright_action_deltas
                ),
                "near_upright_pwm_delta_rms": (
                    255.0 * rms(near_upright_action_deltas)
                    if near_upright_action_deltas
                    else None
                ),
                "near_upright_alpha_dot_rms_deg_s": rms(
                    np.rad2deg(float(row["alpha_dot_rad_s"]))
                    for row in near_upright_rows
                ),
                "near_upright_theta_dot_rms_deg_s": rms(
                    np.rad2deg(float(row["theta_dot_rad_s"]))
                    for row in near_upright_rows
                ),
                "capture_count": int(metrics["capture_count"]),
                "capture_loss_count": int(metrics["capture_loss_count"]),
                "longest_capture_duration_s": float(
                    metrics["longest_capture_duration"]
                ),
                "cumulative_reward": metrics["cumulative_reward"],
                "theta_limit_reached": bool(info["theta_limit_reached"]),
            }
        )

    swing_times = [row["swing_up_time_s"] for row in episode_rows]
    stabilization_times = [row["stabilization_time_s"] for row in episode_rows]
    balance_times = [row["balance_time_s"] for row in episode_rows]
    returns = [row["cumulative_reward"] for row in episode_rows]
    swing_mean, swing_std = _mean_std(swing_times)
    stabilization_mean, stabilization_std = _mean_std(stabilization_times)
    balance_mean, balance_std = _mean_std(balance_times)
    return_mean, return_std = _mean_std(returns)
    near_time_mean, near_time_std = _mean_std(
        [row["near_upright_time_s"] for row in episode_rows]
    )
    near_action_mean, near_action_std = _mean_std(
        [row["near_upright_mean_abs_action"] for row in episode_rows]
    )
    near_delta_mean, near_delta_std = _mean_std(
        [row["near_upright_action_delta_rms"] for row in episode_rows]
    )
    near_pwm_delta_mean, near_pwm_delta_std = _mean_std(
        [row["near_upright_pwm_delta_rms"] for row in episode_rows]
    )
    near_alpha_dot_mean, near_alpha_dot_std = _mean_std(
        [row["near_upright_alpha_dot_rms_deg_s"] for row in episode_rows]
    )
    near_theta_dot_mean, near_theta_dot_std = _mean_std(
        [row["near_upright_theta_dot_rms_deg_s"] for row in episode_rows]
    )
    capture_count_mean, capture_count_std = _mean_std(
        [row["capture_count"] for row in episode_rows]
    )
    capture_loss_mean, capture_loss_std = _mean_std(
        [row["capture_loss_count"] for row in episode_rows]
    )
    longest_capture_mean, longest_capture_std = _mean_std(
        [row["longest_capture_duration_s"] for row in episode_rows]
    )
    successes = sum(row["swing_up_success"] for row in episode_rows)
    success_rate = successes / int(episodes)
    total_evaluation_steps = sum(row["steps"] for row in episode_rows)
    guard_activation_pct = (
        sum(
            row["theta_guard_activation_pct"] * row["steps"] / 100.0
            for row in episode_rows
        )
        / total_evaluation_steps
        * 100.0
    )

    summary = {
        "label": str(label),
        "initialization_mode": str(initialization_mode),
        "episodes": int(episodes),
        "swing_up_success_rate_pct": 100.0 * success_rate,
        "swing_up_success_std_pct": 100.0
        * math.sqrt(success_rate * (1.0 - success_rate)),
        "swing_up_time_mean_s": swing_mean,
        "swing_up_time_std_s": swing_std,
        "stabilization_time_mean_s": stabilization_mean,
        "stabilization_time_std_s": stabilization_std,
        "balance_time_mean_s": balance_mean,
        "balance_time_std_s": balance_std,
        "cumulative_reward_mean": return_mean,
        "cumulative_reward_std": return_std,
        "theta_limit_activation_rate_pct": 100.0
        * sum(row["theta_limit_reached"] for row in episode_rows)
        / int(episodes),
        "theta_guard_activation_rate_pct": guard_activation_pct,
        "theta_guard_episode_rate_pct": 100.0
        * sum(row["theta_guard_reached"] for row in episode_rows)
        / int(episodes),
        "max_abs_theta_mean_deg": float(
            np.mean([row["max_abs_theta_deg"] for row in episode_rows])
        ),
        "max_abs_theta_max_deg": float(
            np.max([row["max_abs_theta_deg"] for row in episode_rows])
        ),
        "closest_approach_mean_deg": float(
            np.mean([row["closest_approach_deg"] for row in episode_rows])
        ),
        "closest_approach_min_deg": float(
            np.min([row["closest_approach_deg"] for row in episode_rows])
        ),
        "mean_abs_requested_action": float(
            np.mean([row["mean_abs_requested_action"] for row in episode_rows])
        ),
        "near_upright_time_mean_s": near_time_mean,
        "near_upright_time_std_s": near_time_std,
        "near_upright_mean_abs_action": near_action_mean,
        "near_upright_mean_abs_action_std": near_action_std,
        "near_upright_action_delta_rms": near_delta_mean,
        "near_upright_action_delta_rms_std": near_delta_std,
        "near_upright_pwm_delta_rms": near_pwm_delta_mean,
        "near_upright_pwm_delta_rms_std": near_pwm_delta_std,
        "near_upright_alpha_dot_rms_deg_s": near_alpha_dot_mean,
        "near_upright_alpha_dot_rms_std_deg_s": near_alpha_dot_std,
        "near_upright_theta_dot_rms_deg_s": near_theta_dot_mean,
        "near_upright_theta_dot_rms_std_deg_s": near_theta_dot_std,
        "capture_count_mean": capture_count_mean,
        "capture_count_std": capture_count_std,
        "capture_loss_count_mean": capture_loss_mean,
        "capture_loss_count_std": capture_loss_std,
        "zero_capture_loss_rate_pct": 100.0
        * sum(row["capture_loss_count"] == 0 for row in episode_rows)
        / int(episodes),
        "longest_capture_duration_mean_s": longest_capture_mean,
        "longest_capture_duration_std_s": longest_capture_std,
    }
    for name, value in summary.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise FloatingPointError(f"Non-finite evaluation metric: {name}")

    prefix = output_dir / f"evaluation_{label}"
    write_csv(prefix.with_name(prefix.name + "_episodes.csv"), episode_rows)
    write_csv(prefix.with_name(prefix.name + "_steps.csv"), step_rows)
    prefix.with_name(prefix.name + "_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def plot_progress(episodes_csv, evaluations_csv, output_path):
    def read_rows(path):
        path = Path(path)
        if not path.exists() or path.stat().st_size == 0:
            return []
        with path.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    episodes = read_rows(episodes_csv)
    evaluations = read_rows(evaluations_csv)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)

    if episodes:
        x = [int(row["global_step"]) for row in episodes]
        axes[0, 0].plot(
            x, [float(row["cumulative_reward"]) for row in episodes], marker="o"
        )
        axes[0, 1].plot(
            x, [float(row["balance_time_s"]) for row in episodes], marker="o"
        )
    axes[0, 0].set(title="Training episode return", xlabel="Environment step")
    axes[0, 1].set(title="Training balance time", xlabel="Environment step", ylabel="s")

    if evaluations:
        x_eval = [int(row["global_step"]) for row in evaluations]
        axes[1, 0].plot(
            x_eval,
            [float(row["swing_up_success_rate_pct"]) for row in evaluations],
            marker="o",
        )
        axes[1, 1].plot(
            x_eval,
            [float(row["cumulative_reward_mean"]) for row in evaluations],
            marker="o",
        )
    axes[1, 0].set(
        title="Deterministic swing-up success",
        xlabel="Environment step",
        ylabel="%",
        ylim=(-2, 102),
    )
    axes[1, 1].set(title="Deterministic mean return", xlabel="Environment step")
    for axis in axes.flat:
        axis.grid(alpha=0.3)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
