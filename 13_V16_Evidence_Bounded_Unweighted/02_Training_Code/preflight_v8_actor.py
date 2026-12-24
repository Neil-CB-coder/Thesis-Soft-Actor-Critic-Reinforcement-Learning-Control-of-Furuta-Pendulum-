"""Gate V16 training by testing the proven V8 actor on the V16 plant."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from training_utils import build_agent, build_env, load_config


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "configs" / "sac_v16_supported_finetune_pilot_120k.json"
V8_CHECKPOINT = (
    ROOT.parent
    / "v8_online_learning"
    / "seed_v8_step260000"
    / "step_000260000.pt"
)
RESULTS = ROOT / "preflight"


def evaluate(config: dict, randomized: bool, episodes: int, seed_base: int):
    env = build_env(config, evaluation=not randomized)
    agent = build_agent(env, config)
    source = torch.load(V8_CHECKPOINT, map_location=agent.device, weights_only=False)
    agent.actor.load_state_dict(source["agent"]["actor"])

    rows = []
    for episode in range(episodes):
        options = {"initialization_mode": "downward"}
        if randomized:
            options["training_progress"] = 1.0
        state, reset_info = env.reset(seed=seed_base + episode, options=options)
        terminated = truncated = False
        previous_action = None
        action_deltas = []
        while not (terminated or truncated):
            action = agent.select_action(state, evaluate=True)
            scalar = float(action[0])
            if previous_action is not None:
                action_deltas.append(abs(scalar - previous_action))
            previous_action = scalar
            state, _, terminated, truncated, info = env.step(action)
        metrics = info["episode_metrics"]
        rows.append(
            {
                "randomized": int(randomized),
                "episode": episode + 1,
                "seed": seed_base + episode,
                "swing_up_success": int(metrics["swing_up_success"]),
                "swing_up_time_s": metrics["swing_up_time"],
                "balance_time_s": metrics["balance_time"],
                "closest_approach_deg": float(
                    np.rad2deg(metrics["min_abs_alpha_error"])
                ),
                "max_abs_theta_deg": float(
                    np.rad2deg(metrics["max_abs_theta"])
                ),
                "theta_limit_terminated": int(terminated),
                "mean_abs_action": metrics["mean_abs_requested_action"],
                "mean_abs_action_delta": float(np.mean(action_deltas)),
                "actuator_time_constant_s": reset_info["episode_dynamics"][
                    "actuator_time_constant_s"
                ],
                "theta_damping_multiplier": reset_info["episode_dynamics"][
                    "theta_damping_multiplier"
                ],
                "positive_gear_multiplier": reset_info["episode_dynamics"][
                    "positive_gear_multiplier"
                ],
                "negative_gear_multiplier": reset_info["episode_dynamics"][
                    "negative_gear_multiplier"
                ],
                "command_delay_steps": reset_info["episode_dynamics"][
                    "command_delay_steps"
                ],
            }
        )
    env.close()
    return rows


def summarize(name: str, rows: list[dict]):
    successes = [row for row in rows if row["swing_up_success"]]
    return {
        "case": name,
        "episodes": len(rows),
        "swing_up_success_rate_pct": 100.0 * len(successes) / len(rows),
        "mean_swing_up_time_s_successes": (
            None
            if not successes
            else float(np.mean([row["swing_up_time_s"] for row in successes]))
        ),
        "mean_balance_time_s": float(
            np.mean([row["balance_time_s"] for row in rows])
        ),
        "mean_closest_approach_deg": float(
            np.mean([row["closest_approach_deg"] for row in rows])
        ),
        "theta_limit_termination_rate_pct": 100.0
        * np.mean([row["theta_limit_terminated"] for row in rows]),
        "mean_abs_action": float(np.mean([row["mean_abs_action"] for row in rows])),
        "mean_abs_action_delta": float(
            np.mean([row["mean_abs_action_delta"] for row in rows])
        ),
    }


def main():
    config = load_config(CONFIG_PATH)
    nominal = evaluate(config, randomized=False, episodes=30, seed_base=202616100)
    randomized = evaluate(config, randomized=True, episodes=100, seed_base=202616200)
    rows = nominal + randomized
    summaries = [
        summarize("nominal", nominal),
        summarize("full_narrow_randomization", randomized),
    ]

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "v8_actor_episode_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "v8_actor_summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    print(json.dumps(summaries, indent=2), flush=True)

    if summaries[0]["swing_up_success_rate_pct"] < 95.0:
        raise RuntimeError("Nominal V16 preflight failed; training is not authorized")


if __name__ == "__main__":
    main()
