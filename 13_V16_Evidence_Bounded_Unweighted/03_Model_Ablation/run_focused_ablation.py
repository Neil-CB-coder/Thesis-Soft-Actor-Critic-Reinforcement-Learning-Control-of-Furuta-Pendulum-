"""Refine the V8-actor ablation around theta passivity and actuator lag."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import run_v8_actor_ablation as base


def replace(parameters, **changes):
    result = dict(parameters)
    result.update(changes)
    return result


FOCUSED_CASES = [
    (
        "only_theta_damping_corrected",
        replace(base.V8, theta_damping=base.CORRECTED["theta_damping"]),
    ),
    (
        "only_theta_stiffness_removed",
        replace(base.V8, theta_stiffness=0.0),
    ),
    (
        "only_theta_friction_corrected",
        replace(
            base.V8,
            theta_friction_dynamic=base.CORRECTED["theta_friction_dynamic"],
            theta_friction_static=base.CORRECTED["theta_friction_static"],
        ),
    ),
    (
        "theta_damping_plus_stiffness_corrected",
        replace(
            base.V8,
            theta_damping=base.CORRECTED["theta_damping"],
            theta_stiffness=0.0,
        ),
    ),
    (
        "theta_damping_plus_friction_corrected",
        replace(
            base.V8,
            theta_damping=base.CORRECTED["theta_damping"],
            theta_friction_dynamic=base.CORRECTED["theta_friction_dynamic"],
            theta_friction_static=base.CORRECTED["theta_friction_static"],
        ),
    ),
    (
        "theta_stiffness_plus_friction_corrected",
        replace(
            base.V8,
            theta_stiffness=0.0,
            theta_friction_dynamic=base.CORRECTED["theta_friction_dynamic"],
            theta_friction_static=base.CORRECTED["theta_friction_static"],
        ),
    ),
    (
        "corrected_restore_v8_theta_damping",
        replace(base.CORRECTED, theta_damping=base.V8["theta_damping"]),
    ),
    (
        "corrected_restore_v8_theta_stiffness",
        replace(base.CORRECTED, theta_stiffness=base.V8["theta_stiffness"]),
    ),
    (
        "corrected_restore_v8_theta_friction",
        replace(
            base.CORRECTED,
            theta_friction_dynamic=base.V8["theta_friction_dynamic"],
            theta_friction_static=base.V8["theta_friction_static"],
        ),
    ),
    (
        "corrected_lag_25pct",
        replace(
            base.CORRECTED,
            actuator_time_constant=0.25
            * base.CORRECTED["actuator_time_constant"],
        ),
    ),
    (
        "corrected_lag_50pct",
        replace(
            base.CORRECTED,
            actuator_time_constant=0.5
            * base.CORRECTED["actuator_time_constant"],
        ),
    ),
    (
        "corrected_lag_75pct",
        replace(
            base.CORRECTED,
            actuator_time_constant=0.75
            * base.CORRECTED["actuator_time_constant"],
        ),
    ),
]


def make_plot(summaries):
    names = [row["case"] for row in summaries]
    success = [row["swing_up_success_rate_pct"] for row in summaries]
    closest = [row["closest_approach_mean_deg"] for row in summaries]
    fig, axes = plt.subplots(2, 1, figsize=(14, 11), constrained_layout=True)
    axes[0].bar(names, success, color="#2980b9")
    axes[0].set_ylabel("Swing-up success (%)")
    axes[0].set_ylim(0, 105)
    axes[1].bar(names, closest, color="#d35400")
    axes[1].set_ylabel("Mean closest upright error (deg)")
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", rotation=35)
        for label in axis.get_xticklabels():
            label.set_horizontalalignment("right")
    fig.suptitle("Focused V8 actor ablation: theta passivity and actuator lag")
    fig.savefig(base.RESULTS / "focused_theta_lag_ablation.png", dpi=180)
    plt.close(fig)


def main():
    base.EPISODES_PER_CASE = 15
    checkpoint = torch.load(
        base.CHECKPOINT, map_location="cpu", weights_only=False
    )
    agent = base.build_agent(checkpoint)
    config = checkpoint["config"]
    all_rows = []
    summaries = []
    for case_name, parameters in FOCUSED_CASES:
        rows = base.run_case(case_name, parameters, agent, config)
        summary = base.summarize(case_name, rows)
        all_rows.extend(rows)
        summaries.append(summary)
        print(json.dumps(summary, sort_keys=True), flush=True)
    base.write_csv(base.RESULTS / "focused_episode_metrics.csv", all_rows)
    base.write_csv(base.RESULTS / "focused_summary.csv", summaries)
    (base.RESULTS / "focused_parameters.json").write_text(
        json.dumps({name: values for name, values in FOCUSED_CASES}, indent=2),
        encoding="utf-8",
    )
    make_plot(summaries)
    print(f"Saved focused ablation to {base.RESULTS}")


if __name__ == "__main__":
    main()
