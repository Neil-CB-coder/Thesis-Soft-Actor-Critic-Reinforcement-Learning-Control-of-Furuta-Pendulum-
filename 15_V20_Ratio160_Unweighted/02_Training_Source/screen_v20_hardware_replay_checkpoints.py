"""Screen V20 hardware-replay actors on one matched hard downward seed set."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from qualify_v20_delay_centered import balance_30
from training_utils import build_agent, build_env, evaluate_policy, load_config


ROOT = Path(__file__).resolve().parent
CONFIG = load_config(
    ROOT / "configs/sac_v20_ratio160_hardware_capture_refinement_15k.json"
)
RUN = ROOT / "training_runs/v20_ratio160_hardware_capture_refinement_20261122"
OUTPUT = RUN / "hard_seed_screen"
BASE = (
    ROOT
    / "training_runs/v20_delay_centered_hard_extended_20261121"
    / "best_observed_ratio_160.pt"
)
SEED_BASE = 202711500


def centered_metrics(path: Path) -> dict[str, float]:
    theta = []
    theta_within = []
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if abs(float(row["alpha_error_deg"])) <= 10.0:
                value = float(row["theta_deg"])
                theta.append(value)
                theta_within.append(abs(value) <= 30.0)
    return {
        "upright_theta_mean_deg": float(np.mean(theta)),
        "upright_theta_rmse_deg": float(np.sqrt(np.mean(np.square(theta)))),
        "upright_theta_within_30_pct": float(100.0 * np.mean(theta_within)),
    }


def evaluate(label: str, checkpoint_path: Path) -> tuple[dict, dict]:
    env = build_env(CONFIG)
    agent = build_agent(env, CONFIG)
    checkpoint = torch.load(
        checkpoint_path, map_location=agent.device, weights_only=False
    )
    agent.actor.load_state_dict(checkpoint["agent"]["actor"])
    env.close()
    directory = OUTPUT / label
    summary = evaluate_policy(
        agent,
        CONFIG,
        episodes=5,
        seed_base=SEED_BASE,
        output_dir=directory,
        label=label,
        initialization_mode="downward",
    )
    steps = directory / f"evaluation_{label}_steps.csv"
    row = {
        "label": label,
        "checkpoint": str(checkpoint_path.resolve()),
        "balance_time_30deg_mean_s": balance_30(steps),
        **centered_metrics(steps),
        **summary,
    }
    qualification = {
        "swing_up_100pct": row["swing_up_success_rate_pct"] == 100.0,
        "zero_capture_loss": row["capture_loss_count_mean"] == 0.0,
        "guard_free": row["theta_guard_episode_rate_pct"] == 0.0,
        "limit_free": row["theta_limit_activation_rate_pct"] == 0.0,
        "balance30_at_least_8s": row["balance_time_30deg_mean_s"] >= 8.0,
        "jitter_at_most_8pwm": row["near_upright_pwm_delta_rms"] <= 8.0,
    }
    qualification["qualified"] = all(qualification.values())
    return row, qualification


def main() -> None:
    checkpoints = {"ratio160_base": BASE}
    for path in sorted((RUN / "checkpoints").glob("step_*.pt")):
        checkpoints[path.stem] = path
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    decisions = {}
    for label, path in checkpoints.items():
        row, decision = evaluate(label, path)
        rows.append(row)
        decisions[label] = decision
        print(
            f"{label}: balance30={row['balance_time_30deg_mean_s']:.3f}s "
            f"jitter={row['near_upright_pwm_delta_rms']:.3f} "
            f"theta_rmse={row['upright_theta_rmse_deg']:.2f}deg "
            f"success={row['swing_up_success_rate_pct']:.0f}% "
            f"losses={row['capture_loss_count_mean']:.1f} "
            f"qualified={decision['qualified']}",
            flush=True,
        )
    qualifying = [row for row in rows if decisions[row["label"]]["qualified"]]
    qualifying.sort(
        key=lambda row: (
            row["balance_time_30deg_mean_s"],
            -row["near_upright_pwm_delta_rms"],
            -row["upright_theta_rmse_deg"],
        ),
        reverse=True,
    )
    report = {
        "seed_base": SEED_BASE,
        "episodes_per_checkpoint": 5,
        "qualification_gates": {
            "swing_up_success_rate_pct": 100.0,
            "capture_loss_count_mean": 0.0,
            "theta_guard_episode_rate_pct": 0.0,
            "theta_limit_activation_rate_pct": 0.0,
            "balance_time_30deg_mean_s_min": 8.0,
            "near_upright_pwm_delta_rms_max": 8.0,
        },
        "decisions": decisions,
        "qualifying": qualifying,
        "results": rows,
    }
    (OUTPUT / "results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    if qualifying:
        winner = qualifying[0]
        source = torch.load(
            Path(winner["checkpoint"]), map_location="cpu", weights_only=False
        )
        source["hardware_replay_hard_seed_selection"] = winner
        torch.save(source, OUTPUT / "qualified_winner.pt")
        print(f"QUALIFIED WINNER: {winner['label']}", flush=True)
    else:
        print("NO DIRECT CHECKPOINT QUALIFIED", flush=True)


if __name__ == "__main__":
    main()
