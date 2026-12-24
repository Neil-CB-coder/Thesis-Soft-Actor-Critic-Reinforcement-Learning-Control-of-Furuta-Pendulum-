"""Select a V16 checkpoint on matched nominal and randomized evaluations."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from training_utils import build_agent, build_env, load_config


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "training_runs" / "v16_supported_finetune_pilot_120k_20261115"
CONFIG = load_config(ROOT / "configs" / "sac_v16_supported_finetune_pilot_120k.json")
V8 = ROOT.parent / "v8_online_learning" / "seed_v8_step260000" / "step_000260000.pt"
CHECKPOINTS = {
    "v8_source": V8,
    "v16_step_030k": RUN / "checkpoints" / "step_000030000.pt",
    "v16_step_050k": RUN / "checkpoints" / "step_000050000.pt",
    "v16_step_060k": RUN / "checkpoints" / "step_000060000.pt",
    "v16_step_070k": RUN / "checkpoints" / "step_000070000.pt",
    "v16_step_080k": RUN / "checkpoints" / "step_000080000.pt",
    "v16_step_090k": RUN / "checkpoints" / "step_000090000.pt",
}
OUTPUT = RUN / "checkpoint_selection"


def evaluate(checkpoint_path: Path, randomized: bool, episodes: int, seed_base: int):
    env = build_env(CONFIG, evaluation=not randomized)
    agent = build_agent(env, CONFIG)
    checkpoint = torch.load(checkpoint_path, map_location=agent.device, weights_only=False)
    agent.actor.load_state_dict(checkpoint["agent"]["actor"])
    rows = []
    for episode in range(episodes):
        options = {"initialization_mode": "downward"}
        if randomized:
            options["training_progress"] = 1.0
        state, _ = env.reset(seed=seed_base + episode, options=options)
        terminated = truncated = False
        has_swung_up = False
        previous_action = None
        post_alpha_error = []
        post_alpha_dot = []
        post_theta_dot = []
        post_action_delta = []
        while not (terminated or truncated):
            action = agent.select_action(state, evaluate=True)
            scalar = float(action[0])
            next_state, _, terminated, truncated, info = env.step(action)
            has_swung_up = has_swung_up or bool(info["has_swung_up"])
            if has_swung_up:
                physical = info["physical_state"]
                post_alpha_error.append(float(info["alpha_error"]))
                post_theta_dot.append(float(physical[2]))
                post_alpha_dot.append(float(physical[3]))
                if previous_action is not None:
                    post_action_delta.append(scalar - previous_action)
            previous_action = scalar
            state = next_state
        metrics = info["episode_metrics"]
        rms = lambda values: None if not values else float(np.sqrt(np.mean(np.square(values))))
        rows.append(
            {
                "episode": episode + 1,
                "seed": seed_base + episode,
                "randomized": int(randomized),
                "swing_up_success": int(metrics["swing_up_success"]),
                "swing_up_time_s": metrics["swing_up_time"],
                "balance_time_s": metrics["balance_time"],
                "theta_limit_terminated": int(terminated),
                "max_abs_theta_deg": float(np.rad2deg(metrics["max_abs_theta"])),
                "post_swing_alpha_error_rms_deg": (
                    None if not post_alpha_error else float(np.rad2deg(rms(post_alpha_error)))
                ),
                "post_swing_alpha_dot_rms_deg_s": (
                    None if not post_alpha_dot else float(np.rad2deg(rms(post_alpha_dot)))
                ),
                "post_swing_theta_dot_rms_deg_s": (
                    None if not post_theta_dot else float(np.rad2deg(rms(post_theta_dot)))
                ),
                "post_swing_action_delta_rms": rms(post_action_delta),
            }
        )
    env.close()
    return rows


def mean_present(rows, key):
    values = [float(row[key]) for row in rows if row[key] is not None]
    return None if not values else float(np.mean(values))


def summarize(name, condition, rows):
    return {
        "checkpoint": name,
        "condition": condition,
        "episodes": len(rows),
        "swing_up_success_rate_pct": 100.0 * mean_present(rows, "swing_up_success"),
        "swing_up_time_mean_s": mean_present(rows, "swing_up_time_s"),
        "balance_time_mean_s": mean_present(rows, "balance_time_s"),
        "theta_limit_termination_rate_pct": 100.0 * mean_present(rows, "theta_limit_terminated"),
        "max_abs_theta_mean_deg": mean_present(rows, "max_abs_theta_deg"),
        "post_swing_alpha_error_rms_mean_deg": mean_present(rows, "post_swing_alpha_error_rms_deg"),
        "post_swing_alpha_dot_rms_mean_deg_s": mean_present(rows, "post_swing_alpha_dot_rms_deg_s"),
        "post_swing_theta_dot_rms_mean_deg_s": mean_present(rows, "post_swing_theta_dot_rms_deg_s"),
        "post_swing_action_delta_rms_mean": mean_present(rows, "post_swing_action_delta_rms"),
    }


def main():
    missing = [path for path in CHECKPOINTS.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing checkpoints: " + ", ".join(map(str, missing)))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    episode_rows = []
    summaries = []
    for name, path in CHECKPOINTS.items():
        for condition, randomized, episodes, seed in (
            ("nominal", False, 15, 202616500),
            ("randomized", True, 20, 202616600),
        ):
            rows = evaluate(path, randomized, episodes, seed)
            for row in rows:
                row.update({"checkpoint": name, "condition": condition})
            episode_rows.extend(rows)
            summary = summarize(name, condition, rows)
            summaries.append(summary)
            print(json.dumps(summary), flush=True)

    with (OUTPUT / "episode_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(episode_rows[0]))
        writer.writeheader()
        writer.writerows(episode_rows)
    with (OUTPUT / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    (OUTPUT / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
