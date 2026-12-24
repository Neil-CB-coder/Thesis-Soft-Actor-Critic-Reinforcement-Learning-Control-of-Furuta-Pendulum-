"""Train SAC on a selected Furuta model with reproducible artifacts."""

import argparse
import json
from pathlib import Path
import random
from statistics import mean
from datetime import datetime

import numpy as np
import torch

from replay_buffer import ReplayBuffer
from symmetry import mirror_transition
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
    "capture_count",
    "capture_loss_count",
    "longest_capture_duration_s",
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
    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.cuda.is_available() and "torch_cuda_rng_state" in checkpoint:
        torch.cuda.set_rng_state_all(
            [state.cpu() for state in checkpoint["torch_cuda_rng_state"]]
        )
    return checkpoint


def validate_resume_config(saved, replacement):
    """Allow reset/randomization schedules without changing plant semantics."""
    for name in ("seed", "model"):
        if replacement[name] != saved[name]:
            raise ValueError(f"resume config cannot change {name}")

    def environment_semantics(config):
        environment = {
            name: value for name, value in config["environment"].items()
            if name != "initialization"
        }
        domain_randomization = environment.get("domain_randomization")
        if domain_randomization is not None:
            environment["domain_randomization"] = {
                name: value for name, value in domain_randomization.items()
                if name != "curriculum"
            }
        return environment

    saved_environment = environment_semantics(saved)
    replacement_environment = environment_semantics(replacement)
    if replacement_environment != saved_environment:
        raise ValueError(
            "resume config may change only initialization and the domain "
            "randomization strength schedule"
        )
    if replacement["agent"] != saved["agent"]:
        raise ValueError("resume config cannot change agent parameters")

    for name in ("replay_capacity", "batch_size", "updates_per_step"):
        if replacement["training"][name] != saved["training"][name]:
            raise ValueError(f"resume config cannot change training.{name}")


def import_demonstrations(path, replay_buffer):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with np.load(path, allow_pickle=False) as data:
        required = {"states", "actions", "rewards", "next_states", "dones"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"Demonstration dataset missing: {sorted(missing)}")
        arrays = {name: np.asarray(data[name]) for name in required}
    count = len(arrays["states"])
    if count == 0 or any(len(values) != count for values in arrays.values()):
        raise ValueError("Demonstration arrays must have one nonempty common length")
    if not all(np.all(np.isfinite(values)) for name, values in arrays.items()
               if name != "dones"):
        raise FloatingPointError("Demonstration dataset contains non-finite values")
    for index in range(count):
        replay_buffer.add(
            arrays["states"][index],
            arrays["actions"][index],
            arrays["rewards"][index],
            arrays["next_states"][index],
            arrays["dones"][index],
        )
    return path.resolve(), count


def load_actor_state_compatible(actor, source_state):
    """Load an actor, zero-extending only its observation input layer."""
    target_state = actor.state_dict()
    adapted = {}
    expanded_inputs = 0
    for name, target_value in target_state.items():
        if name not in source_state:
            raise KeyError(f"Actor checkpoint is missing {name}")
        source_value = source_state[name]
        if source_value.shape == target_value.shape:
            adapted[name] = source_value
            continue
        if (
            name == "feature_network.0.weight"
            and source_value.ndim == 2
            and target_value.ndim == 2
            and source_value.shape[0] == target_value.shape[0]
            and source_value.shape[1] < target_value.shape[1]
        ):
            expanded = target_value.clone()
            expanded.zero_()
            expanded[:, : source_value.shape[1]].copy_(source_value)
            adapted[name] = expanded
            expanded_inputs = target_value.shape[1] - source_value.shape[1]
            continue
        raise ValueError(
            f"Incompatible actor tensor {name}: checkpoint "
            f"{tuple(source_value.shape)} versus target {tuple(target_value.shape)}"
        )
    actor.load_state_dict(adapted)
    return expanded_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/sac_validated_v2.json", help="Training JSON"
    )
    parser.add_argument("--output", help="Run directory; default is training_runs/<name>_<time>")
    parser.add_argument("--resume", help="Checkpoint to resume; its saved config is used")
    parser.add_argument(
        "--resume-config",
        help="Validated curriculum/schedule override used with --resume",
    )
    parser.add_argument(
        "--demonstrations",
        help="NPZ transitions inserted into replay once before training",
    )
    parser.add_argument(
        "--initialize-actor",
        help="Checkpoint whose actor initializes a new run with a fresh replay buffer",
    )
    parser.add_argument(
        "--initialize-agent",
        help="Checkpoint whose actor and critics initialize a new run without old replay",
    )
    parser.add_argument(
        "--actor-anchor",
        help=(
            "Checkpoint whose actor is used only as the frozen conservative "
            "anchor; requires checkpoint initialization"
        ),
    )
    args = parser.parse_args()

    config = load_config(args.config)
    resume_checkpoint = None
    if args.resume:
        resume_checkpoint = torch.load(
            args.resume, map_location="cpu", weights_only=False
        )
        saved_config = resume_checkpoint["config"]
        if args.resume_config:
            replacement_config = load_config(args.resume_config)
            validate_resume_config(saved_config, replacement_config)
            config = replacement_config
        else:
            config = saved_config
    elif args.resume_config:
        raise ValueError("--resume-config requires --resume")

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
    mirror_replay_rng = np.random.default_rng(seed + 3)
    start_step = 0
    episode = 0
    if args.initialize_actor and args.initialize_agent:
        raise ValueError(
            "Choose only one of --initialize-actor and --initialize-agent"
        )
    if args.actor_anchor and not (args.initialize_actor or args.initialize_agent):
        raise ValueError("--actor-anchor requires checkpoint initialization")
    if args.actor_anchor and args.resume:
        raise ValueError("--actor-anchor cannot be combined with --resume")
    initialization_checkpoint = args.initialize_actor or args.initialize_agent
    if initialization_checkpoint:
        if args.resume:
            raise ValueError("checkpoint initialization cannot be combined with --resume")
        source = torch.load(
            initialization_checkpoint, map_location=agent.device, weights_only=False
        )
        if args.initialize_agent:
            source_agent = source["agent"]
            for name in (
                "actor", "critic_1", "critic_2",
                "target_critic_1", "target_critic_2",
            ):
                getattr(agent, name).load_state_dict(source_agent[name])
            agent.log_alpha.data.copy_(
                source_agent["log_alpha"].to(agent.device)
            )
            scope = "actor_critics_targets_and_temperature"
        else:
            expanded_actor_inputs = load_actor_state_compatible(
                agent.actor, source["agent"]["actor"]
            )
            scope = "actor_only"
        (output_dir / "actor_initialization.json").write_text(
            json.dumps(
                {
                    "source_checkpoint": str(Path(initialization_checkpoint).resolve()),
                    "source_global_step": int(source.get("global_step", -1)),
                    "scope": scope,
                    "replay": "fresh",
                    "optimizers": "fresh",
                    "zero_initialized_observation_inputs": int(
                        expanded_actor_inputs if not args.initialize_agent else 0
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"Initialized {scope} from {Path(initialization_checkpoint).resolve()}",
            flush=True,
        )
        if agent.uses_actor_anchor:
            agent.set_actor_anchor()
            anchor_source_path = Path(
                args.actor_anchor or initialization_checkpoint
            ).resolve()
            if args.actor_anchor:
                anchor_source = torch.load(
                    anchor_source_path,
                    map_location=agent.device,
                    weights_only=False,
                )
                load_actor_state_compatible(
                    agent.actor_anchor,
                    anchor_source["agent"]["actor"],
                )
            (output_dir / "actor_anchor_initialization.json").write_text(
                json.dumps(
                    {
                        "source_checkpoint": str(anchor_source_path),
                        "separate_from_initialized_actor": bool(args.actor_anchor),
                        "upright_weight": agent.actor_anchor_upright_weight,
                        "swing_weight": agent.actor_anchor_swing_weight,
                        "upright_angle_deg": agent.actor_anchor_upright_angle_deg,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(
                f"Anchored actor to {anchor_source_path} "
                f"(upright weight={agent.actor_anchor_upright_weight:g}, "
                f"swing weight={agent.actor_anchor_swing_weight:g}, "
                f"upright angle={agent.actor_anchor_upright_angle_deg:g} deg, "
                f"Q scale={agent.actor_q_scale:g})",
                flush=True,
            )
    if args.resume:
        checkpoint = load_checkpoint(args.resume, agent, replay_buffer)
        start_step = int(checkpoint["global_step"])
        episode = int(checkpoint["episode"])
    if args.demonstrations:
        demonstration_path, demonstration_count = import_demonstrations(
            args.demonstrations, replay_buffer
        )
        (output_dir / "demonstration_import.json").write_text(
            json.dumps(
                {
                    "path": str(demonstration_path),
                    "transitions": demonstration_count,
                    "replay_size_after_import": len(replay_buffer),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"Imported {demonstration_count} demonstration transitions "
            f"from {demonstration_path}",
            flush=True,
        )

    total_steps = int(training["total_steps"])
    if start_step >= total_steps:
        raise ValueError(
            f"Checkpoint step {start_step} already reaches total_steps={total_steps}"
        )
    print(f"Run directory: {output_dir}")
    print(f"Device: {agent.device}")
    print(f"Steps: {start_step} -> {total_steps}")
    print(
        f"Environment: {config['model']}, "
        f"theta limit +/-{config['environment']['theta_limit_deg']} deg"
    )
    actor_update_after = int(
        training.get("actor_update_after", training["update_after"])
    )
    if actor_update_after < int(training["update_after"]):
        raise ValueError("actor_update_after must be >= update_after")
    print(f"Actor updates begin at step {actor_update_after}")
    actor_update_interval = int(training.get("actor_update_interval", 1))
    if actor_update_interval <= 0:
        raise ValueError("actor_update_interval must be positive")
    print(f"Actor update interval: {actor_update_interval} environment step(s)")
    mirror_replay_probability = float(
        training.get("mirror_replay_probability", 0.0)
    )
    print(f"Mirror replay probability: {mirror_replay_probability:g}")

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

        requested_action = np.array([info["requested_action"]], dtype=np.float32)
        replay_buffer.add(
            state, requested_action, reward, next_state, bool(terminated)
        )
        if mirror_replay_rng.random() < mirror_replay_probability:
            replay_buffer.add(
                *mirror_transition(
                    state,
                    requested_action,
                    reward,
                    next_state,
                    bool(terminated),
                )
            )
        state = next_state
        episode_steps += 1

        if (
            global_step >= int(training["update_after"])
            and len(replay_buffer) >= int(training["batch_size"])
        ):
            for _ in range(int(training["updates_per_step"])):
                losses = agent.update(
                    replay_buffer,
                    int(training["batch_size"]),
                    update_actor=(
                        global_step >= actor_update_after
                        and (global_step - actor_update_after)
                        % actor_update_interval == 0
                    ),
                )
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
                    "capture_count": metrics["capture_count"],
                    "capture_loss_count": metrics["capture_loss_count"],
                    "longest_capture_duration_s": metrics[
                        "longest_capture_duration"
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
            try:
                save_checkpoint(
                    output_dir / "checkpoints" / "latest.pt",
                    agent,
                    replay_buffer,
                    config,
                    global_step,
                    episode,
                )
            except PermissionError as error:
                print(
                    "Warning: numbered checkpoint is safe, but latest.pt could "
                    f"not be replaced: {error}",
                    flush=True,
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
