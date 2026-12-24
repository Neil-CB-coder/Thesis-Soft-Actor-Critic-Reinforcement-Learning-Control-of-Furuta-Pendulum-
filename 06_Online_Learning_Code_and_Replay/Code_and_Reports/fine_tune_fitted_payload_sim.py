"""Fine-tune accepted V8 on the hardware-fitted payload simulation.

This remains one SAC actor for swing-up and balance.  The source nominal
simulation replay and collected hardware-condition replay are retained while a
new fitted-payload simulation condition is added.  Deterministic payload and
nominal evaluations are recorded at every checkpoint so adaptation cannot be
promoted solely on its training return.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from condition_replay import ConditionAwareReplay
from online_update import (
    build_agent,
    critic_only_update,
    deterministic_actor_actions,
)


def anchored_sac_update(
    agent,
    replay,
    batch_size: int,
    reference_actor,
    anchor_weight: float,
    entropy_temperature_scale: float,
):
    """One normalized SAC update with a fixed accepted-actor anchor."""
    states, actions, rewards, next_states, dones = replay.sample(batch_size)
    states = torch.as_tensor(states, dtype=torch.float32, device=agent.device)
    actions = torch.as_tensor(actions, dtype=torch.float32, device=agent.device)
    rewards = torch.as_tensor(rewards, dtype=torch.float32, device=agent.device).unsqueeze(1)
    next_states = torch.as_tensor(next_states, dtype=torch.float32, device=agent.device)
    dones = torch.as_tensor(dones, dtype=torch.float32, device=agent.device).unsqueeze(1)
    with torch.no_grad():
        next_actions, next_log_probs, _ = agent.actor.sample(next_states)
        target_q = torch.minimum(
            agent.target_critic_1(next_states, next_actions),
            agent.target_critic_2(next_states, next_actions),
        )
        target_q = rewards + agent.gamma * (1.0 - dones) * (
            target_q
            - entropy_temperature_scale * agent.alpha.detach() * next_log_probs
        )
    critic_1_loss = F.mse_loss(agent.critic_1(states, actions), target_q)
    critic_2_loss = F.mse_loss(agent.critic_2(states, actions), target_q)
    agent.critic_1_optimizer.zero_grad(set_to_none=True)
    critic_1_loss.backward()
    agent.critic_1_optimizer.step()
    agent.critic_2_optimizer.zero_grad(set_to_none=True)
    critic_2_loss.backward()
    agent.critic_2_optimizer.step()

    agent.critic_1.requires_grad_(False)
    agent.critic_2.requires_grad_(False)
    new_actions, log_probs, _ = agent.actor.sample(states)
    actor_q = torch.minimum(
        agent.critic_1(states, new_actions), agent.critic_2(states, new_actions)
    )
    effective_alpha = entropy_temperature_scale * agent.alpha.detach()
    raw_actor_loss = (effective_alpha * log_probs - actor_q).mean()
    normalized_actor_loss = raw_actor_loss / actor_q.abs().mean().detach().clamp(min=1.0)
    current_actions = deterministic_actor_actions(agent.actor, states)
    with torch.no_grad():
        reference_actions = deterministic_actor_actions(reference_actor, states)
    anchor_loss = F.mse_loss(current_actions, reference_actions)
    actor_loss = normalized_actor_loss + anchor_weight * anchor_loss
    agent.actor_optimizer.zero_grad(set_to_none=True)
    actor_loss.backward()
    agent.actor_optimizer.step()
    agent.critic_1.requires_grad_(True)
    agent.critic_2.requires_grad_(True)
    # Alpha is intentionally frozen: the hardware exploration temperature is
    # already calibrated, and changing it caused the rejected ladder to drift.
    with torch.no_grad():
        for target, source in (
            (agent.target_critic_1, agent.critic_1),
            (agent.target_critic_2, agent.critic_2),
        ):
            for target_param, source_param in zip(target.parameters(), source.parameters()):
                target_param.mul_(1.0 - agent.tau)
                target_param.add_(agent.tau * source_param)
    return {
        "critic_1_loss": float(critic_1_loss.item()),
        "critic_2_loss": float(critic_2_loss.item()),
        "raw_actor_loss": float(raw_actor_loss.item()),
        "normalized_actor_loss": float(normalized_actor_loss.item()),
        "actor_anchor_loss": float(anchor_loss.item()),
        "total_actor_loss": float(actor_loss.item()),
        "alpha": float(agent.alpha.detach().item()),
        "effective_alpha": float(effective_alpha.item()),
    }


def slim_checkpoint(source: dict, agent, step: int, report: dict) -> dict:
    return {
        "format": source["format"],
        "config": source["config"],
        "agent": agent.state_dict(),
        "source_global_step": source.get("source_global_step", 0),
        "source_episode": source.get("source_episode", 0),
        "online_update_count": int(source.get("online_update_count", 0)) + step,
        "critic_recalibration_update_count": int(
            source.get("critic_recalibration_update_count", 0)
        ),
        "simulation_adaptation": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed-code-dir", type=Path, required=True)
    parser.add_argument("--simulation-code-dir", type=Path, required=True)
    parser.add_argument("--payload-config", type=Path, required=True)
    parser.add_argument(
        "--payload-eval-config",
        type=Path,
        help="Optional stricter payload config used only for deterministic gates",
    )
    parser.add_argument("--nominal-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--checkpoint-interval", type=int, default=2_500)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate-scale", type=float, default=0.10)
    parser.add_argument("--actor-learning-rate-scale", type=float, default=0.02)
    parser.add_argument("--critic-warmup-steps", type=int, default=2_000)
    parser.add_argument("--actor-anchor-weight", type=float, default=10.0)
    parser.add_argument(
        "--entropy-temperature-scale",
        type=float,
        default=1.0,
        help=(
            "Scale the frozen SAC entropy temperature during simulation adaptation; "
            "the stored source log-alpha is not overwritten"
        ),
    )
    parser.add_argument(
        "--initialize-scope",
        choices=("full-agent", "actor-only"),
        default="full-agent",
        help="Use actor-only to rebuild critics and optimizers for changed dynamics",
    )
    parser.add_argument("--simulation-batch-fraction", type=float, default=0.50)
    parser.add_argument("--nominal-condition-weight", type=float, default=0.20)
    parser.add_argument("--hardware-payload-weight", type=float, default=0.30)
    parser.add_argument("--fitted-sim-weight", type=float, default=0.50)
    parser.add_argument(
        "--reset-fitted-sim-condition",
        action="store_true",
        help="Discard only obsolete synthetic fitted-model replay in the copied checkpoint",
    )
    parser.add_argument("--stop-payload-success-pct", type=float, default=80.0)
    parser.add_argument("--stop-nominal-success-pct", type=float, default=80.0)
    parser.add_argument("--stop-min-balance-s", type=float, default=1.0)
    parser.add_argument(
        "--force-training-initialization-mode",
        choices=("downward", "middle", "near", "upright", "uniform"),
        help="Override the training curriculum while retaining downward evaluations",
    )
    parser.add_argument(
        "--diagnostic-eval-mode",
        choices=("downward", "middle", "near", "upright", "uniform"),
        help=(
            "Optionally record a second payload evaluation from this initial state; "
            "it is diagnostic only and cannot pass the deployment promotion gate"
        ),
    )
    parser.add_argument("--seed", type=int, default=2026103104)
    args = parser.parse_args()
    if args.steps <= 0 or args.checkpoint_interval <= 0 or args.eval_episodes <= 0:
        raise ValueError("steps, checkpoint interval, and eval episodes must be positive")
    if args.entropy_temperature_scale < 0.0:
        raise ValueError("entropy temperature scale must be non-negative")

    source = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if source.get("format") != "furuta_v8_online_checkpoint_v1":
        raise ValueError("Unsupported source checkpoint format")
    replay = ConditionAwareReplay.from_state_dict(source["condition_replay"])
    replay.set_simulation_batch_fraction(args.simulation_batch_fraction)
    condition_name = "payload_50g_r250mm_fitted_sim"
    if args.reset_fitted_sim_condition:
        replay.conditions.pop(condition_name, None)
        replay.condition_sampling_weights = None
        if (
            replay.priority_sampling is not None
            and replay.priority_sampling.get("condition") == condition_name
        ):
            replay.priority_sampling = None
    agent = build_agent(source["config"], args.seed_code_dir)
    if args.initialize_scope == "full-agent":
        agent.load_state_dict(source["agent"])
    else:
        agent.actor.load_state_dict(source["agent"]["actor"])
        agent.log_alpha.data.copy_(source["agent"]["log_alpha"].to(agent.device))
    settings = source["config"]["agent"]
    for optimizer, base_rate, scale in (
        (agent.actor_optimizer, float(settings["learning_rate"]), args.actor_learning_rate_scale),
        (agent.critic_1_optimizer, float(settings["learning_rate"]), args.learning_rate_scale),
        (agent.critic_2_optimizer, float(settings["learning_rate"]), args.learning_rate_scale),
        (agent.alpha_optimizer, float(settings["alpha_learning_rate"]), args.learning_rate_scale),
    ):
        for group in optimizer.param_groups:
            group["lr"] = base_rate * scale
    reference_actor = copy.deepcopy(agent.actor).to(agent.device)
    reference_actor.eval()
    reference_actor.requires_grad_(False)

    simulation_dir = args.simulation_code_dir.resolve()
    sys.path.insert(0, str(simulation_dir))
    from training_utils import build_env, evaluate_policy

    payload_config = json.loads(args.payload_config.read_text(encoding="utf-8"))
    payload_eval_config = (
        json.loads(args.payload_eval_config.read_text(encoding="utf-8"))
        if args.payload_eval_config is not None
        else payload_config
    )
    nominal_config = json.loads(args.nominal_config.read_text(encoding="utf-8"))
    env = build_env(payload_config, evaluation=False)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output = args.output_dir.resolve()
    (output / "checkpoints").mkdir(parents=True, exist_ok=True)
    (output / "evaluations").mkdir(parents=True, exist_ok=True)

    reset_options = {"training_progress": 1.0}
    if args.force_training_initialization_mode is not None:
        reset_options["initialization_mode"] = args.force_training_initialization_mode
    state, _ = env.reset(seed=args.seed, options=reset_options)
    episode = 1
    losses = []
    history = []
    stop_reason = "maximum_steps_reached"
    final_step = 0
    for step in range(1, args.steps + 1):
        final_step = step
        action = agent.select_action(state, evaluate=False)
        next_state, reward, terminated, truncated, info = env.step(action)
        requested_action = np.asarray([info["requested_action"]], dtype=np.float32)
        replay.add_condition_arrays(
            condition_name,
            {
                "states": np.asarray([state], dtype=np.float32),
                "actions": np.asarray([requested_action], dtype=np.float32),
                "rewards": np.asarray([reward], dtype=np.float32),
                "next_states": np.asarray([next_state], dtype=np.float32),
                "dones": np.asarray([terminated], dtype=np.bool_),
            },
        )
        if step == 1:
            active = set(replay.conditions)
            desired = {
                "nominal_no_payload": args.nominal_condition_weight,
                "payload_50g_r250mm": args.hardware_payload_weight,
                condition_name: args.fitted_sim_weight,
            }
            if active == set(desired):
                replay.configure_condition_sampling_weights(desired)
            else:
                # Preserve all unexpected historical conditions rather than drop them.
                replay.configure_condition_sampling_weights(
                    {name: 1.0 for name in sorted(active)}
                )
        if step <= args.critic_warmup_steps:
            update = critic_only_update(agent, replay, args.batch_size)
            update_phase = "critic_warmup"
        else:
            update = anchored_sac_update(
                agent,
                replay,
                args.batch_size,
                reference_actor,
                args.actor_anchor_weight,
                args.entropy_temperature_scale,
            )
            update_phase = "anchored_sac"
        if not all(math.isfinite(value) for value in update.values()):
            raise FloatingPointError(f"Non-finite SAC update at step {step}: {update}")
        losses.append(update)
        state = next_state
        if terminated or truncated:
            episode += 1
            state, _ = env.reset(
                seed=args.seed + episode,
                options=reset_options,
            )

        if step % 500 == 0:
            recent = losses[-500:]
            text = ", ".join(
                f"{name}={np.mean([item[name] for item in recent]):.4g}"
                for name in recent[-1]
            )
            print(
                f"step={step} episode={episode} fitted_payload_replay="
                f"{len(replay.conditions[condition_name])} phase={update_phase} {text}",
                flush=True,
            )

        if step % args.checkpoint_interval == 0 or step == args.steps:
            payload_summary = evaluate_policy(
                agent,
                payload_eval_config,
                args.eval_episodes,
                seed_base=args.seed + 1_000_000 + step,
                output_dir=output / "evaluations",
                label=f"payload_step_{step:06d}",
                initialization_mode="downward",
            )
            nominal_summary = evaluate_policy(
                agent,
                nominal_config,
                args.eval_episodes,
                seed_base=args.seed + 2_000_000 + step,
                output_dir=output / "evaluations",
                label=f"nominal_step_{step:06d}",
                initialization_mode="downward",
            )
            diagnostic_summary = None
            if args.diagnostic_eval_mode is not None:
                diagnostic_summary = evaluate_policy(
                    agent,
                    payload_config,
                    args.eval_episodes,
                    seed_base=args.seed + 3_000_000 + step,
                    output_dir=output / "evaluations",
                    label=(
                        f"payload_{args.diagnostic_eval_mode}_step_{step:06d}"
                    ),
                    initialization_mode=args.diagnostic_eval_mode,
                )
            record = {
                "adaptation_step": step,
                "episode": episode,
                "payload": payload_summary,
                "nominal": nominal_summary,
                "payload_diagnostic": diagnostic_summary,
                "condition_counts": replay.condition_counts(),
                "simulation_batch_fraction": replay.simulation_batch_fraction,
                "condition_sampling_weights": replay.condition_sampling_weights,
                "learning_rate_scale": args.learning_rate_scale,
                "actor_learning_rate_scale": args.actor_learning_rate_scale,
                "critic_warmup_steps": args.critic_warmup_steps,
                "actor_anchor_weight": args.actor_anchor_weight,
                "entropy_temperature_scale": args.entropy_temperature_scale,
                "initialize_scope": args.initialize_scope,
                "forced_training_initialization_mode": (
                    args.force_training_initialization_mode
                ),
                "update_phase": update_phase,
                "latest_losses": losses[-1],
            }
            history.append(record)
            path = output / "checkpoints" / f"payload_fit_step_{step:06d}.pt"
            torch.save(slim_checkpoint(source, agent, step, record), path)
            latest_full = copy.copy(source)
            latest_full["agent"] = agent.state_dict()
            latest_full["condition_replay"] = replay.state_dict()
            latest_full["online_update_count"] = int(
                source.get("online_update_count", 0)
            ) + step
            latest_full["simulation_adaptation"] = record
            torch.save(latest_full, output / "checkpoints" / "latest_full.pt")
            (output / "adaptation_history.json").write_text(
                json.dumps(history, indent=2), encoding="utf-8"
            )
            print(
                "EVAL "
                f"step={step} payload_success={payload_summary['swing_up_success_rate_pct']:.1f}% "
                f"payload_theta_limit={payload_summary['theta_limit_activation_rate_pct']:.1f}% "
                f"nominal_success={nominal_summary['swing_up_success_rate_pct']:.1f}%"
                + (
                    ""
                    if diagnostic_summary is None
                    else (
                        f" {args.diagnostic_eval_mode}_balance="
                        f"{diagnostic_summary['balance_time_mean_s']:.3f}s"
                        f" {args.diagnostic_eval_mode}_stable_end="
                        f"{diagnostic_summary['stabilization_time_mean_s']}"
                    )
                ),
                flush=True,
            )
            payload_stabilized = (
                payload_summary["stabilization_time_mean_s"] is not None
                and payload_summary["balance_time_mean_s"] >= args.stop_min_balance_s
            )
            promotion_gate = (
                payload_summary["swing_up_success_rate_pct"]
                >= args.stop_payload_success_pct
                and payload_stabilized
                and payload_summary["theta_limit_activation_rate_pct"] <= 20.0
                and nominal_summary["swing_up_success_rate_pct"]
                >= args.stop_nominal_success_pct
                and nominal_summary["theta_limit_activation_rate_pct"] <= 20.0
            )
            record["promotion_gate_passed"] = bool(promotion_gate)
            (output / "adaptation_history.json").write_text(
                json.dumps(history, indent=2), encoding="utf-8"
            )
            if promotion_gate:
                stop_reason = "payload_swingup_stabilization_gate_passed"
                print(f"PROMOTION GATE PASSED at step={step}", flush=True)
                break

    # Preserve the full replay only once, at the final step, for later continual
    # hardware adaptation.  Ladder checkpoints stay small and evaluation-only.
    final = copy.copy(source)
    final["agent"] = agent.state_dict()
    final["condition_replay"] = replay.state_dict()
    final["online_update_count"] = int(source.get("online_update_count", 0)) + final_step
    final["simulation_adaptation"] = history[-1]
    full_path = output / "checkpoints" / "payload_fit_final_full.pt"
    torch.save(final, full_path)
    print(json.dumps({
        "status": "complete",
        "stop_reason": stop_reason,
        "final_step": final_step,
        "full_checkpoint": str(full_path),
        "history": history,
    }, indent=2))


if __name__ == "__main__":
    main()
