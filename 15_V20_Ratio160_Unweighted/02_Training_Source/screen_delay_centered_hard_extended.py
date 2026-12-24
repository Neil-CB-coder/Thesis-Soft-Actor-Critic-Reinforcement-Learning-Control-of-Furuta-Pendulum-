"""Extend the delay-centered interpolation search on the hard downward seeds."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch

from qualify_v20_delay_centered import balance_30
from training_utils import build_agent, build_env, evaluate_policy


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "training_runs/v20_v18_delay_centered_10k_20261121/checkpoints"
OUTPUT = ROOT / "training_runs/v20_delay_centered_hard_extended_20261121"
RATIOS = (1.6, 1.7, 1.8, 1.9, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0)
SEED_BASE = 202711500


def main():
    baseline = torch.load(
        RUN / "step_000005000.pt", map_location="cpu", weights_only=False
    )
    trained = torch.load(
        RUN / "step_000010000.pt", map_location="cpu", weights_only=False
    )
    actor0 = baseline["agent"]["actor"]
    actor1 = trained["agent"]["actor"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    checkpoints = {}
    for ratio in RATIOS:
        label = f"ratio_{int(round(ratio * 100)):03d}"
        checkpoint = copy.deepcopy(baseline)
        checkpoint["agent"]["actor"] = {
            name: (
                actor0[name] + ratio * (actor1[name] - actor0[name])
                if actor0[name].is_floating_point()
                else actor0[name].clone()
            )
            for name in actor0
        }
        config = checkpoint["config"]
        env = build_env(config)
        agent = build_agent(env, config)
        agent.load_state_dict(checkpoint["agent"])
        env.close()
        eval_dir = OUTPUT / label
        summary = evaluate_policy(
            agent,
            config,
            episodes=5,
            seed_base=SEED_BASE,
            output_dir=eval_dir,
            label=label,
            initialization_mode="downward",
        )
        steps = eval_dir / f"evaluation_{label}_steps.csv"
        row = {
            "label": label,
            "ratio": ratio,
            "balance_time_30deg_mean_s": balance_30(steps),
            **summary,
        }
        rows.append(row)
        checkpoints[label] = checkpoint
        print(
            f"{label}: balance30={row['balance_time_30deg_mean_s']:.3f}s "
            f"jitter={row['near_upright_pwm_delta_rms']:.3f} "
            f"success={row['swing_up_success_rate_pct']:.1f}% "
            f"losses={row['capture_loss_count_mean']:.3f} "
            f"guard={row['theta_guard_episode_rate_pct']:.1f}%",
            flush=True,
        )
    qualifying = [
        row for row in rows
        if row["balance_time_30deg_mean_s"] >= 8.0
        and row["near_upright_pwm_delta_rms"] <= 8.0
        and row["swing_up_success_rate_pct"] == 100.0
        and row["capture_loss_count_mean"] == 0.0
        and row["theta_guard_episode_rate_pct"] == 0.0
        and row["theta_limit_activation_rate_pct"] == 0.0
    ]
    qualifying.sort(
        key=lambda row: (
            row["balance_time_30deg_mean_s"],
            -row["near_upright_pwm_delta_rms"],
        ),
        reverse=True,
    )
    (OUTPUT / "results.json").write_text(
        json.dumps(
            {"seed_base": SEED_BASE, "qualifying": qualifying, "results": rows},
            indent=2,
        ),
        encoding="utf-8",
    )
    if qualifying:
        winner = qualifying[0]
        checkpoint = checkpoints[winner["label"]]
        checkpoint["hard_seed_selection"] = winner
        torch.save(checkpoint, OUTPUT / "hard_seed_winner.pt")
        print(f"HARD-SEED QUALIFIER: {winner['label']}", flush=True)
    else:
        print("NO HARD-SEED QUALIFIER", flush=True)


if __name__ == "__main__":
    main()
