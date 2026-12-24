"""Fine downward screening around the promising 0.60 interpolation ratio."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch

from qualify_v20_delay_centered import balance_30
from training_utils import build_agent, build_env, evaluate_policy


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "training_runs/v20_v18_delay_centered_10k_20261121/checkpoints"
OUTPUT = ROOT / "training_runs/v20_delay_centered_fine_20261121"


def main():
    baseline_checkpoint = torch.load(
        RUN / "step_000005000.pt", map_location="cpu", weights_only=False
    )
    candidate_checkpoint = torch.load(
        RUN / "step_000010000.pt", map_location="cpu", weights_only=False
    )
    baseline_actor = baseline_checkpoint["agent"]["actor"]
    candidate_actor = candidate_checkpoint["agent"]["actor"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results = []
    checkpoints = {}
    for integer_ratio in range(50, 71):
        ratio = integer_ratio / 100.0
        label = f"ratio_{integer_ratio:03d}"
        checkpoint = copy.deepcopy(baseline_checkpoint)
        checkpoint["agent"]["actor"] = {
            name: (
                baseline_actor[name]
                + ratio * (candidate_actor[name] - baseline_actor[name])
                if baseline_actor[name].is_floating_point()
                else baseline_actor[name].clone()
            )
            for name in baseline_actor
        }
        config = checkpoint["config"]
        env = build_env(config)
        agent = build_agent(env, config)
        agent.load_state_dict(checkpoint["agent"])
        env.close()
        evaluation_dir = OUTPUT / "evaluations" / label
        summary = evaluate_policy(
            agent,
            config,
            episodes=5,
            seed_base=202611500,
            output_dir=evaluation_dir,
            label=label,
            initialization_mode="downward",
        )
        steps_path = evaluation_dir / f"evaluation_{label}_steps.csv"
        row = {
            "label": label,
            "ratio": ratio,
            "balance_time_30deg_mean_s": balance_30(steps_path),
            **summary,
        }
        results.append(row)
        checkpoints[label] = checkpoint
        print(
            f"{label}: balance30={row['balance_time_30deg_mean_s']:.3f}s "
            f"jitter={row['near_upright_pwm_delta_rms']:.3f} "
            f"success={row['swing_up_success_rate_pct']:.1f}% "
            f"losses={row['capture_loss_count_mean']:.3f}",
            flush=True,
        )
    qualifying = [
        row for row in results
        if row["swing_up_success_rate_pct"] == 100.0
        and row["capture_loss_count_mean"] == 0.0
        and row["theta_guard_episode_rate_pct"] == 0.0
        and row["balance_time_30deg_mean_s"] >= 8.0
        and row["near_upright_pwm_delta_rms"] <= 8.0
    ]
    qualifying.sort(
        key=lambda row: (
            row["balance_time_30deg_mean_s"],
            -row["near_upright_pwm_delta_rms"],
        ),
        reverse=True,
    )
    report = {
        "qualification_thresholds": {
            "balance_time_30deg_mean_s": 8.0,
            "near_upright_pwm_delta_rms": 8.0,
            "swing_up_success_rate_pct": 100.0,
            "capture_loss_count_mean": 0.0,
            "theta_guard_episode_rate_pct": 0.0,
        },
        "qualifying_labels": [row["label"] for row in qualifying],
        "results": results,
    }
    (OUTPUT / "results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    if qualifying:
        winner = qualifying[0]
        checkpoint = checkpoints[winner["label"]]
        checkpoint["fine_interpolation_selection"] = winner
        torch.save(checkpoint, OUTPUT / "coarse_winner.pt")
        print(f"QUALIFYING DOWNWARD WINNER: {winner['label']}", flush=True)
    else:
        print("NO DOWNWARD QUALIFIER", flush=True)


if __name__ == "__main__":
    main()
