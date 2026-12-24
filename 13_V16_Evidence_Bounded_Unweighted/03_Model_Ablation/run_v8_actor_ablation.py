"""Evaluate the proven V8 actor under isolated V13/V15 model changes."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch

from furuta_env import FurutaEnv
from sac_agent import SACAgent


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
CHECKPOINT = (
    WORKSPACE
    / "v8_online_learning"
    / "seed_v8_step260000"
    / "step_000260000.pt"
)
MODEL = ROOT / "models" / "furuta_v8_ablation_base.xml"
ACTUATOR_MAP = ROOT / "models" / "v8_reference_runtime_map.json"
RESULTS = ROOT / "results"
EPISODES_PER_CASE = 30
SEED_BASE = 202616000


V8 = {
    "positive_gear": 0.3369388946727032,
    "negative_gear": 0.3795276574109474,
    "positive_deadzone_pwm": 48.8,
    "negative_deadzone_pwm": 58.66,
    "theta_damping": 0.03768622945940115,
    "theta_stiffness": 0.013106442004180584,
    "theta_friction_dynamic": 0.0016823806751752512,
    "theta_friction_static": 0.0016823806751752512,
    "theta_stribeck_velocity": 0.1,
    "alpha_damping": 0.001543,
    "alpha_friction": 0.0,
    "actuator_time_constant": 0.000001,
}

CORRECTED = {
    "positive_gear": 0.43750567904000964,
    "negative_gear": 0.4161685293912005,
    "positive_deadzone_pwm": 46.37681159420291,
    "negative_deadzone_pwm": 44.7530864197531,
    "theta_damping": 0.05695774838549004,
    "theta_stiffness": 0.0,
    "theta_friction_dynamic": 0.001357255473850483,
    "theta_friction_static": 0.006348381306689352,
    "theta_stribeck_velocity": 0.1,
    "alpha_damping": 0.0010648599158631885,
    "alpha_friction": 0.0008706952233243643,
    "actuator_time_constant": 0.07212272233554393,
}

GROUPS = {
    "motor_map": (
        "positive_gear",
        "negative_gear",
        "positive_deadzone_pwm",
        "negative_deadzone_pwm",
    ),
    "theta_passive": (
        "theta_damping",
        "theta_stiffness",
        "theta_friction_dynamic",
        "theta_friction_static",
        "theta_stribeck_velocity",
    ),
    "alpha_passive": ("alpha_damping", "alpha_friction"),
    "actuator_lag": ("actuator_time_constant",),
}


def with_groups(base, source, groups):
    result = dict(base)
    for group in groups:
        for name in GROUPS[group]:
            result[name] = source[name]
    return result


CASES = [
    ("v8_reference", dict(V8)),
    ("corrected_full", dict(CORRECTED)),
    ("only_corrected_motor_map", with_groups(V8, CORRECTED, ["motor_map"])),
    (
        "only_corrected_theta_passive",
        with_groups(V8, CORRECTED, ["theta_passive"]),
    ),
    (
        "only_corrected_alpha_passive",
        with_groups(V8, CORRECTED, ["alpha_passive"]),
    ),
    ("only_corrected_actuator_lag", with_groups(V8, CORRECTED, ["actuator_lag"])),
    (
        "corrected_without_motor_map",
        with_groups(CORRECTED, V8, ["motor_map"]),
    ),
    (
        "corrected_without_theta_passive",
        with_groups(CORRECTED, V8, ["theta_passive"]),
    ),
    (
        "corrected_without_alpha_passive",
        with_groups(CORRECTED, V8, ["alpha_passive"]),
    ),
    (
        "corrected_without_actuator_lag",
        with_groups(CORRECTED, V8, ["actuator_lag"]),
    ),
]


def build_agent(checkpoint):
    agent_cfg = checkpoint["config"]["agent"]
    agent = SACAgent(
        state_dim=5,
        action_dim=1,
        action_low=np.array([-1.0], dtype=np.float32),
        action_high=np.array([1.0], dtype=np.float32),
        hidden_dim=int(agent_cfg["hidden_dim"]),
        learning_rate=float(agent_cfg["learning_rate"]),
        gamma=float(agent_cfg["gamma"]),
        tau=float(agent_cfg["tau"]),
        alpha_learning_rate=float(agent_cfg["alpha_learning_rate"]),
    )
    agent.load_state_dict(checkpoint["agent"])
    return agent


def build_env(config):
    env_cfg = config["environment"]
    return FurutaEnv(
        xml_path=MODEL,
        actuator_map_path=ACTUATOR_MAP,
        max_episode_time=float(env_cfg["episode_time_s"]),
        theta_limit=np.deg2rad(float(env_cfg["theta_limit_deg"])),
        reward_weights=env_cfg["reward_weights"],
        theta_limit_penalty=float(env_cfg["theta_limit_penalty"]),
        theta_guard=np.deg2rad(float(env_cfg["theta_guard_deg"])),
        theta_guard_penalty_weight=float(env_cfg["theta_guard_penalty_weight"]),
        theta_velocity_scale=np.deg2rad(
            float(env_cfg["theta_velocity_scale_deg_s"])
        ),
        alpha_velocity_scale=np.deg2rad(
            float(env_cfg["alpha_velocity_scale_deg_s"])
        ),
        observation_theta_scale=np.deg2rad(float(env_cfg["theta_limit_deg"])),
        initialization=env_cfg["initialization"],
        domain_randomization=None,
        command_delay_steps=0,
        command_queue_observation_steps=0,
    )


def configure_case(env, parameters):
    theta_joint = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "theta"
    )
    alpha_joint = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "alpha"
    )
    theta_dof = int(env.model.jnt_dofadr[theta_joint])
    alpha_dof = int(env.model.jnt_dofadr[alpha_joint])

    env.model.jnt_stiffness[theta_joint] = parameters["theta_stiffness"]
    env.model.dof_damping[theta_dof] = parameters["theta_damping"]
    env.model.dof_damping[alpha_dof] = parameters["alpha_damping"]
    env.model.dof_frictionloss[alpha_dof] = parameters["alpha_friction"]
    env.model.actuator_gear[env.positive_motor_id, 0] = parameters[
        "positive_gear"
    ]
    env.model.actuator_gear[env.negative_motor_id, 0] = parameters[
        "negative_gear"
    ]

    env.base_theta_damping = parameters["theta_damping"]
    env.base_alpha_damping = parameters["alpha_damping"]
    env.base_positive_gear = parameters["positive_gear"]
    env.base_negative_gear = parameters["negative_gear"]
    env.base_positive_deadzone_pwm = parameters["positive_deadzone_pwm"]
    env.base_negative_deadzone_pwm = parameters["negative_deadzone_pwm"]
    env.base_theta_friction_dynamic = parameters["theta_friction_dynamic"]
    env.base_theta_friction_static = parameters["theta_friction_static"]
    env.base_theta_stribeck_velocity = parameters["theta_stribeck_velocity"]
    env.base_actuator_time_constant = parameters["actuator_time_constant"]


def run_case(case_name, parameters, agent, config):
    env = build_env(config)
    configure_case(env, parameters)
    rows = []
    for episode in range(1, EPISODES_PER_CASE + 1):
        state, _ = env.reset(
            seed=SEED_BASE + episode,
            options={"initialization_mode": "downward"},
        )
        terminated = truncated = False
        first_action = None
        while not (terminated or truncated):
            action = agent.select_action(state, evaluate=True)
            if first_action is None:
                first_action = float(action[0])
            state, _, terminated, truncated, info = env.step(action)
        metrics = info["episode_metrics"]
        rows.append(
            {
                "case": case_name,
                "episode": episode,
                "seed": SEED_BASE + episode,
                "swing_up_success": int(metrics["swing_up_success"]),
                "swing_up_time_s": metrics["swing_up_time"],
                "stabilization_time_s": metrics["stabilization_time"],
                "balance_time_s": metrics["balance_time"],
                "closest_approach_deg": float(
                    np.rad2deg(metrics["min_abs_alpha_error"])
                ),
                "max_abs_theta_deg": float(
                    np.rad2deg(metrics["max_abs_theta"])
                ),
                "mean_abs_requested_action": metrics[
                    "mean_abs_requested_action"
                ],
                "theta_limit_terminated": int(bool(terminated)),
                "first_action": first_action,
            }
        )
    env.close()
    return rows


def mean_present(rows, name):
    values = [float(row[name]) for row in rows if row[name] not in (None, "")]
    return None if not values else float(np.mean(values))


def summarize(case_name, rows):
    return {
        "case": case_name,
        "episodes": len(rows),
        "swing_up_success_rate_pct": 100.0
        * sum(row["swing_up_success"] for row in rows)
        / len(rows),
        "swing_up_time_mean_s": mean_present(rows, "swing_up_time_s"),
        "balance_time_mean_s": mean_present(rows, "balance_time_s"),
        "closest_approach_mean_deg": mean_present(rows, "closest_approach_deg"),
        "closest_approach_min_deg": min(
            float(row["closest_approach_deg"]) for row in rows
        ),
        "max_abs_theta_mean_deg": mean_present(rows, "max_abs_theta_deg"),
        "theta_limit_termination_rate_pct": 100.0
        * sum(row["theta_limit_terminated"] for row in rows)
        / len(rows),
        "mean_abs_requested_action": mean_present(
            rows, "mean_abs_requested_action"
        ),
        "mean_first_action": mean_present(rows, "first_action"),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_plot(summaries):
    names = [row["case"] for row in summaries]
    success = [row["swing_up_success_rate_pct"] for row in summaries]
    closest = [row["closest_approach_mean_deg"] for row in summaries]
    figure, axes = plt.subplots(2, 1, figsize=(13, 10), constrained_layout=True)
    axes[0].bar(names, success, color="#2e86de")
    axes[0].set_ylabel("Swing-up success (%)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(names, closest, color="#e67e22")
    axes[1].set_ylabel("Mean closest upright error (deg; lower is better)")
    axes[1].grid(axis="y", alpha=0.25)
    for axis in axes:
        axis.tick_params(axis="x", rotation=35)
        for label in axis.get_xticklabels():
            label.set_horizontalalignment("right")
    figure.suptitle("V8 actor model-component ablation (30 matched downward starts)")
    figure.savefig(RESULTS / "v8_actor_model_ablation.png", dpi=180)
    plt.close(figure)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if checkpoint["global_step"] != 260000:
        raise ValueError("Expected the proven V8 step-260000 checkpoint")
    config = checkpoint["config"]
    agent = build_agent(checkpoint)

    all_rows = []
    summaries = []
    for case_name, parameters in CASES:
        rows = run_case(case_name, parameters, agent, config)
        summary = summarize(case_name, rows)
        all_rows.extend(rows)
        summaries.append(summary)
        print(json.dumps(summary, sort_keys=True), flush=True)

    write_csv(RESULTS / "ablation_episode_metrics.csv", all_rows)
    write_csv(RESULTS / "ablation_summary.csv", summaries)
    (RESULTS / "ablation_parameters.json").write_text(
        json.dumps(
            {
                "checkpoint": str(CHECKPOINT),
                "checkpoint_step": checkpoint["global_step"],
                "episodes_per_case": EPISODES_PER_CASE,
                "matched_seed_base": SEED_BASE,
                "v8_parameters": V8,
                "corrected_parameters": CORRECTED,
                "cases": {name: parameters for name, parameters in CASES},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    make_plot(summaries)

    reference = next(row for row in summaries if row["case"] == "v8_reference")
    if reference["swing_up_success_rate_pct"] == 0.0:
        raise RuntimeError(
            "The V8 reference did not reproduce swing-up; do not interpret the "
            "component ablations until the evaluation harness is reconciled."
        )
    print(f"Saved ablation results to {RESULTS}")


if __name__ == "__main__":
    main()
