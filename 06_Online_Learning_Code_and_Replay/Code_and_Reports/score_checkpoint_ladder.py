"""Score V8 online checkpoints before selecting a hardware evaluation candidate.

This is a screening tool, not a simulator.  It measures policy drift on retained
nominal replay and compares deterministic actions with the stochastic commands
from successful hardware swing-up trajectories.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from condition_replay import ConditionAwareReplay
from online_update import build_agent, deterministic_actions
from v8_hardware_transitions import V8Semantics, read_rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument(
        "--evaluation-replay-checkpoint",
        type=Path,
        help="Checkpoint providing the common hardware states used for guard screening",
    )
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--seed-code-dir", type=Path, required=True)
    parser.add_argument("--training-config", type=Path, required=True)
    parser.add_argument("--model-xml", type=Path, required=True)
    parser.add_argument("--successful-csv", type=Path, action="append", required=True)
    parser.add_argument("--guard-eval-deg", type=float, default=75.0)
    parser.add_argument("--require-centering-improvement", action="store_true")
    parser.add_argument(
        "--selection-mode",
        choices=("imitation", "centering"),
        default="imitation",
    )
    parser.add_argument("--max-nominal-drift-mae", type=float, default=0.05)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_checkpoint(path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "furuta_v8_online_checkpoint_v1":
        raise ValueError(f"Unsupported checkpoint format: {path}")
    return checkpoint


def load_agent(checkpoint: dict, seed_code_dir: Path):
    agent = build_agent(checkpoint["config"], seed_code_dir)
    agent.load_state_dict(checkpoint["agent"])
    return agent


def sign_reversals(values: np.ndarray, deadband: float = 0.05) -> int:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    signs = np.sign(values[np.abs(values) >= deadband])
    return int(np.count_nonzero(signs[1:] != signs[:-1])) if len(signs) > 1 else 0


def action_metrics(predicted: np.ndarray, target: np.ndarray) -> dict:
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    error = predicted - target
    target_sign = np.sign(target)
    active = np.abs(target) >= 0.05
    sign_agreement = (
        float(np.mean(np.sign(predicted[active]) == target_sign[active]))
        if np.any(active)
        else 1.0
    )
    return {
        "count": int(len(error)),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "max_abs": float(np.max(np.abs(error))),
        "sign_agreement": sign_agreement,
    }


def centering_metrics(
    actions: np.ndarray,
    states: np.ndarray,
    theta_normalization_deg: float,
    mask: np.ndarray,
) -> dict:
    actions = np.asarray(actions, dtype=np.float64).reshape(-1)
    theta_deg = np.asarray(states, dtype=np.float64)[:, 0] * theta_normalization_deg
    mask = np.asarray(mask, dtype=np.bool_)
    values = -np.sign(theta_deg[mask]) * actions[mask]
    if not len(values):
        raise ValueError("Guard screening mask is empty")
    return {
        "count": int(len(values)),
        "mean_centering_command": float(values.mean()),
        "center_directed_fraction": float(np.mean(values > 0.05)),
    }


def load_successful_trajectories(
    paths: list[Path], semantics: V8Semantics
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    all_states = []
    all_actions = []
    all_near = []
    episodes = []
    for path in paths:
        rows = read_rows(path)
        states = np.asarray([semantics.observation(row) for row in rows[:-1]])
        actions = np.asarray(
            [float(row["command_action"]) for row in rows[:-1]], dtype=np.float32
        ).reshape(-1, 1)
        alpha_error = np.abs(np.arctan2(states[:, 1], states[:, 2]))
        near = alpha_error <= math.radians(20.0)
        all_states.append(states)
        all_actions.append(actions)
        all_near.append(near)
        episodes.append(
            {
                "path": str(path.resolve()),
                "sha256": sha256(path),
                "state_start": int(sum(len(item) for item in all_states[:-1])),
                "state_count": int(len(states)),
                "near_upright_count": int(near.sum()),
                "recorded_action_reversals": sign_reversals(actions),
            }
        )
    return (
        np.concatenate(all_states),
        np.concatenate(all_actions),
        np.concatenate(all_near),
        episodes,
    )


def finite_latest_losses(checkpoint: dict) -> bool:
    report = checkpoint.get("last_update_report") or {}
    losses = report.get("latest_losses") or {}
    return bool(losses) and all(math.isfinite(float(value)) for value in losses.values())


def main() -> None:
    args = parse_args()
    reference_checkpoint = load_checkpoint(args.reference)
    reference_agent = load_agent(reference_checkpoint, args.seed_code_dir)
    replay = ConditionAwareReplay.from_state_dict(
        reference_checkpoint["condition_replay"]
    )
    nominal = replay.conditions.get("nominal_no_payload")
    if nominal is None or not len(nominal):
        raise ValueError("Reference checkpoint has no nominal_no_payload replay")
    nominal_states = np.asarray(nominal.data["states"], dtype=np.float32)
    reference_nominal_actions = deterministic_actions(reference_agent, nominal_states)

    evaluation_replay_checkpoint = load_checkpoint(
        args.evaluation_replay_checkpoint or args.reference
    )
    evaluation_replay = ConditionAwareReplay.from_state_dict(
        evaluation_replay_checkpoint["condition_replay"]
    )
    hardware_states = np.asarray(
        sum(
            (bucket.data["states"] for bucket in evaluation_replay.conditions.values()),
            [],
        ),
        dtype=np.float32,
    )
    theta_normalization_deg = float(
        evaluation_replay_checkpoint["config"]["environment"]["theta_limit_deg"]
    )
    theta_deg = hardware_states[:, 0] * theta_normalization_deg
    guard_mask = np.abs(theta_deg) >= args.guard_eval_deg
    alpha_error = np.abs(np.arctan2(hardware_states[:, 1], hardware_states[:, 2]))
    guard_near_mask = guard_mask & (alpha_error <= math.radians(20.0))
    reference_hardware_actions = deterministic_actions(
        reference_agent, hardware_states
    )
    reference_guard_centering = centering_metrics(
        reference_hardware_actions,
        hardware_states,
        theta_normalization_deg,
        guard_mask,
    )
    reference_guard_near_centering = centering_metrics(
        reference_hardware_actions,
        hardware_states,
        theta_normalization_deg,
        guard_near_mask,
    )

    semantics = V8Semantics.from_files(args.training_config, args.model_xml)
    successful_states, recorded_actions, near_mask, episodes = (
        load_successful_trajectories(args.successful_csv, semantics)
    )
    reference_success_actions = deterministic_actions(
        reference_agent, successful_states
    )

    candidates = []
    for path in args.checkpoint:
        checkpoint = load_checkpoint(path)
        agent = load_agent(checkpoint, args.seed_code_dir)
        nominal_actions = deterministic_actions(agent, nominal_states)
        success_actions = deterministic_actions(agent, successful_states)
        hardware_actions = deterministic_actions(agent, hardware_states)
        nominal_drift = action_metrics(nominal_actions, reference_nominal_actions)
        success_imitation = action_metrics(success_actions, recorded_actions)
        near_imitation = action_metrics(
            success_actions[near_mask], recorded_actions[near_mask]
        )
        guard_centering = centering_metrics(
            hardware_actions,
            hardware_states,
            theta_normalization_deg,
            guard_mask,
        )
        guard_near_centering = centering_metrics(
            hardware_actions,
            hardware_states,
            theta_normalization_deg,
            guard_near_mask,
        )
        episode_reversals = []
        for episode in episodes:
            start = episode["state_start"]
            end = start + episode["state_count"]
            episode_reversals.append(sign_reversals(success_actions[start:end]))
        update_report = checkpoint.get("last_update_report") or {}
        candidates.append(
            {
                "path": str(path.resolve()),
                "sha256": sha256(path),
                "online_update_count": int(checkpoint.get("online_update_count", 0)),
                "simulation_batch_fraction": float(
                    checkpoint["condition_replay"]["simulation_batch_fraction"]
                ),
                "hardware_transition_count": int(
                    checkpoint.get("hardware_transition_count", 0)
                ),
                "finite_latest_losses": finite_latest_losses(checkpoint),
                "latest_losses": update_report.get("latest_losses"),
                "nominal_drift_from_reference": nominal_drift,
                "successful_trajectory_imitation": success_imitation,
                "near_upright_imitation": near_imitation,
                "guard_centering": guard_centering,
                "guard_near_upright_centering": guard_near_centering,
                "guard_centering_change_from_reference": float(
                    guard_centering["mean_centering_command"]
                    - reference_guard_centering["mean_centering_command"]
                ),
                "guard_near_upright_centering_change_from_reference": float(
                    guard_near_centering["mean_centering_command"]
                    - reference_guard_near_centering["mean_centering_command"]
                ),
                "deterministic_reversals_by_episode": episode_reversals,
                "mean_abs_change_from_reference_on_success_states": float(
                    np.mean(np.abs(success_actions - reference_success_actions))
                ),
            }
        )

    baseline_success = action_metrics(reference_success_actions, recorded_actions)
    baseline_near = action_metrics(
        reference_success_actions[near_mask], recorded_actions[near_mask]
    )
    reference_screen_score = float(
        baseline_success["mae"] + baseline_near["mae"]
    )
    for item in candidates:
        item["successful_mae_improvement_from_reference"] = float(
            baseline_success["mae"]
            - item["successful_trajectory_imitation"]["mae"]
        )
        item["near_upright_mae_improvement_from_reference"] = float(
            baseline_near["mae"] - item["near_upright_imitation"]["mae"]
        )
        # This score is only a pre-hardware screening heuristic.  Near-upright
        # matching is emphasized, with a smaller penalty for nominal drift.
        item["screen_score_lower_is_better"] = float(
            item["successful_trajectory_imitation"]["mae"]
            + item["near_upright_imitation"]["mae"]
            + 0.5 * item["nominal_drift_from_reference"]["mae"]
        )
        item["centering_promotion_score_higher_is_better"] = float(
            item["guard_centering_change_from_reference"]
            + item["guard_near_upright_centering_change_from_reference"]
            - 0.5 * item["nominal_drift_from_reference"]["mae"]
        )
    if args.selection_mode == "centering":
        eligible = [
            item
            for item in candidates
            if item["finite_latest_losses"]
            and item["nominal_drift_from_reference"]["mae"]
            <= args.max_nominal_drift_mae
            and item["guard_centering_change_from_reference"] > 0.0
            and item["guard_near_upright_centering_change_from_reference"] > 0.0
            and item["successful_trajectory_imitation"]["sign_agreement"] >= 0.94
        ]
        selected = (
            max(
                eligible,
                key=lambda item: item[
                    "centering_promotion_score_higher_is_better"
                ],
            )
            if eligible
            else None
        )
    else:
        eligible = [
            item
            for item in candidates
            if item["finite_latest_losses"]
            and item["screen_score_lower_is_better"] < reference_screen_score
            and item["successful_mae_improvement_from_reference"] > 0.0
            and item["near_upright_mae_improvement_from_reference"] >= 0.0
            and (
                not args.require_centering_improvement
                or (
                    item["guard_centering_change_from_reference"] > 0.0
                    and item[
                        "guard_near_upright_centering_change_from_reference"
                    ]
                    > 0.0
                )
            )
        ]
        selected = (
            min(eligible, key=lambda item: item["screen_score_lower_is_better"])
            if eligible
            else None
        )
    report = {
        "status": "PASS",
        "method": (
            "Offline policy screening only; no plant simulation and no claim of "
            "hardware success. "
            + (
                "Centering selection requires positive guard-region deltas within the nominal-drift bound."
                if args.selection_mode == "centering"
                else "Lower screen score is better."
            )
        ),
        "selection_mode": args.selection_mode,
        "max_nominal_drift_mae": float(args.max_nominal_drift_mae),
        "reference": {
            "path": str(args.reference.resolve()),
            "sha256": sha256(args.reference),
            "online_update_count": int(reference_checkpoint.get("online_update_count", 0)),
            "simulation_batch_fraction": float(
                reference_checkpoint["condition_replay"]["simulation_batch_fraction"]
            ),
            "hardware_transition_count": int(
                reference_checkpoint.get("hardware_transition_count", 0)
            ),
            "nominal_state_count": int(len(nominal_states)),
            "successful_trajectory_imitation": baseline_success,
            "near_upright_imitation": baseline_near,
            "guard_centering": reference_guard_centering,
            "guard_near_upright_centering": reference_guard_near_centering,
            "screen_score_lower_is_better": reference_screen_score,
        },
        "successful_hardware_episodes": episodes,
        "successful_state_count": int(len(successful_states)),
        "near_upright_state_count": int(near_mask.sum()),
        "guard_evaluation": {
            "state_source_checkpoint": str(
                (args.evaluation_replay_checkpoint or args.reference).resolve()
            ),
            "theta_normalization_deg": theta_normalization_deg,
            "guard_eval_deg": float(args.guard_eval_deg),
            "guard_state_count": int(guard_mask.sum()),
            "guard_near_upright_state_count": int(guard_near_mask.sum()),
            "positive_command_accelerates_positive_theta": True,
        },
        "candidates": candidates,
        "selected_for_next_hardware_gate": (
            {
                "path": selected["path"],
                "sha256": selected["sha256"],
                "online_update_count": selected["online_update_count"],
                "screen_score_lower_is_better": selected[
                    "screen_score_lower_is_better"
                ],
                "centering_promotion_score_higher_is_better": selected[
                    "centering_promotion_score_higher_is_better"
                ],
            }
            if selected is not None
            else None
        ),
        "selection_decision": (
            "candidate_selected"
            if selected is not None
            else (
                "no candidate improved guard centering within the nominal-drift bound"
                if args.selection_mode == "centering"
                else "no candidate improved both successful-trajectory and near-upright imitation while beating the reference screen score"
            )
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    markdown = [
        "# V8 payload checkpoint ladder screening",
        "",
        "This is an offline policy screen using retained real hardware states. It is not a simulated rollout and does not establish hardware success.",
        "",
        "| Updates | Finite | Success MAE | Near-upright MAE | Nominal drift MAE | Guard centering delta | Near-upright guard delta | Reversals seed 13/15 | Screen score |",
        "|---:|:---:|---:|---:|---:|---:|---:|:---:|---:|",
        (
            f"| 5 (reference) | yes | {baseline_success['mae']:.6f} "
            f"| {baseline_near['mae']:.6f} | 0.000000 | 0.000000 | 0.000000 | 2/2 "
            f"| {reference_screen_score:.6f} |"
        ),
    ]
    for item in candidates:
        reversals = "/".join(str(value) for value in item["deterministic_reversals_by_episode"])
        markdown.append(
            f"| {item['online_update_count']} | {'yes' if item['finite_latest_losses'] else 'no'} "
            f"| {item['successful_trajectory_imitation']['mae']:.6f} "
            f"| {item['near_upright_imitation']['mae']:.6f} "
            f"| {item['nominal_drift_from_reference']['mae']:.6f} "
            f"| {item['guard_centering_change_from_reference']:.6f} "
            f"| {item['guard_near_upright_centering_change_from_reference']:.6f} "
            f"| {reversals} | {item['screen_score_lower_is_better']:.6f} |"
        )
    markdown.append("")
    if selected is None:
        markdown.append(
            "**No checkpoint passed the promotion screen.** "
            + (
                "None improved both guard-region and near-upright guard centering within the nominal-drift bound."
                if args.selection_mode == "centering"
                else "None improved both the full successful trajectories and their near-upright subset relative to u000005."
            )
        )
    else:
        markdown.append(
            f"Selected for the next deterministic hardware gate: **u{selected['online_update_count']:06d}**."
        )
    markdown.extend(
        [
            "",
            "The selection is a conservative screening result. The safety envelope and deterministic hardware evaluation remain mandatory.",
        ]
    )
    args.output.with_suffix(".md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
