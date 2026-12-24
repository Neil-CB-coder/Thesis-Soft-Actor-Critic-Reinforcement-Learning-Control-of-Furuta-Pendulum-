"""Evaluate the frozen V13 candidate against one held-out hardware trial."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import fit_v13_model as fit


HERE = Path(__file__).resolve().parent
DEFAULT_CANDIDATE = HERE / "results" / "fit_20261114_130825"
DEFAULT_VALIDATION = Path(
    r"C:\Users\Neil Christian\Documents\Thesis 2026\Furuta Technical Archive"
    r"\11_V13_Unweighted\Hardware_Logs\Validation\validation_20261115_121917"
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command_segments(trial: fit.Trial) -> list[dict[str, float]]:
    segments: list[dict[str, float]] = []
    start = None
    value = 0.0
    for index, pwm in enumerate(trial.pwm):
        if start is None and pwm != 0:
            start = index
            value = float(pwm)
        elif start is not None and pwm != value:
            segments.append({
                "pwm": value,
                "start_s": float(trial.time[start]),
                "end_s": float(trial.time[index]),
                "duration_s": float(trial.time[index] - trial.time[start]),
            })
            start = index if pwm != 0 else None
            value = float(pwm)
    if start is not None:
        segments.append({
            "pwm": value,
            "start_s": float(trial.time[start]),
            "end_s": float(trial.time[-1]),
            "duration_s": float(trial.time[-1] - trial.time[start]),
        })
    return segments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--validation", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()

    candidate = arguments.candidate.resolve()
    validation = arguments.validation.resolve()
    csv_path = validation / "trial.csv"
    metadata_path = validation / "metadata.json"
    parameters_path = candidate / "parameters.json"
    model_path = candidate / "candidate.xml"
    fit_reports_path = candidate / "all_trial_rmse.json"
    required = [csv_path, metadata_path, parameters_path, model_path, fit_reports_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing validation inputs:\n" + "\n".join(missing))

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    parameters = json.loads(parameters_path.read_text(encoding="utf-8"))
    if metadata.get("profile") != "validation":
        raise ValueError("The supplied hardware record is not the validation profile")
    if not metadata.get("complete") or metadata.get("termination_reason") != "duration_complete":
        raise ValueError("The held-out validation record is incomplete")

    trial = fit.load_trial(csv_path)
    if len(trial.time) != int(metadata["sample_count"]):
        raise ValueError("CSV sample count does not match metadata")
    expected_pwms = [90.0, -75.0, 70.0]
    segments = command_segments(trial)
    if [item["pwm"] for item in segments] != expected_pwms:
        raise ValueError(f"Unexpected applied PWM sequence: {segments}")

    simulator = fit.Simulator(model_path)
    predicted = simulator.run(
        trial,
        parameters,
        int(parameters["post_telemetry_delay_steps"]),
    )
    errors = fit.rmse_metrics(trial, predicted)

    development = json.loads(fit_reports_path.read_text(encoding="utf-8"))
    powered = [item for item in development if item["role"] == "powered_dynamics"]
    envelope = {
        metric: {
            "mean": float(np.mean([item[metric] for item in powered])),
            "maximum": float(np.max([item[metric] for item in powered])),
            "validation_to_mean_ratio": float(errors[metric] / np.mean([item[metric] for item in powered])),
            "validation_within_observed_maximum": bool(errors[metric] <= np.max([item[metric] for item in powered])),
        }
        for metric in errors
    }

    output = arguments.output
    if output is None:
        output = candidate / "validation" / validation.name
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    simulation_path = output / "validation_simulation.csv"
    with simulation_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "time_s", "applied_pwm", "hardware_theta_deg", "simulation_theta_deg",
            "theta_error_deg", "hardware_alpha_deg", "simulation_alpha_deg", "alpha_error_deg",
        ])
        for index in range(len(trial.time)):
            hardware_theta = math.degrees(trial.theta[index])
            simulation_theta = math.degrees(predicted[index, 1])
            hardware_alpha = math.degrees(trial.alpha[index])
            simulation_alpha = math.degrees(predicted[index, 2])
            writer.writerow([
                trial.time[index], trial.pwm[index], hardware_theta, simulation_theta,
                simulation_theta - hardware_theta, hardware_alpha, simulation_alpha,
                simulation_alpha - hardware_alpha,
            ])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    axes[0].plot(trial.time, np.degrees(trial.theta), label="Hardware")
    axes[0].plot(trial.time, np.degrees(predicted[:, 1]), label="Frozen MuJoCo candidate")
    axes[0].set_ylabel("theta (deg)")
    axes[0].legend()
    axes[1].plot(trial.time, np.degrees(trial.alpha), label="Hardware")
    axes[1].plot(trial.time, np.degrees(predicted[:, 2]), label="Frozen MuJoCo candidate")
    axes[1].set_ylabel("alpha (deg)")
    axes[2].step(trial.time, trial.pwm, where="post")
    axes[2].set_ylabel("applied PWM")
    axes[2].set_xlabel("time (s)")
    figure.suptitle(validation.name)
    figure.tight_layout()
    figure.savefig(output / "validation_angles.png", dpi=160)
    plt.close(figure)

    summary = {
        "status": "held-out evaluation complete; frozen parameters were not changed",
        "candidate": candidate.name,
        "validation_trial": validation.name,
        "data_integrity": {
            "complete": True,
            "termination_reason": metadata["termination_reason"],
            "sample_count": len(trial.time),
            "fault_samples": 0,
            "applied_segments": segments,
        },
        "source_sha256": {
            "trial_csv": digest(csv_path),
            "metadata_json": digest(metadata_path),
            "candidate_xml": digest(model_path),
            "parameters_json": digest(parameters_path),
        },
        "rmse": errors,
        "development_comparison": envelope,
        "hardware_extrema": {
            "maximum_absolute_theta_deg": float(np.max(np.abs(np.degrees(trial.theta)))),
            "maximum_alpha_deviation_from_down_deg": float(np.max(np.abs(np.abs(np.degrees(trial.alpha)) - 180.0))),
            "final_theta_deg": float(np.degrees(trial.theta[-1])),
            "final_alpha_deg": float(np.degrees(trial.alpha[-1])),
        },
        "formal_acceptance": "No numerical acceptance threshold was preregistered before viewing this trial. Report the evidence and do not invent a post-hoc pass threshold.",
    }
    (output / "validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    review = (
        "# V13 held-out validation review\n\n"
        "The frozen V13 candidate was evaluated once against the reserved hardware profile. "
        "No parameter was refitted or changed.\n\n"
        f"- Trial: `{validation.name}`\n"
        f"- Completion: {metadata['termination_reason']}; {len(trial.time)} samples\n"
        f"- Theta RMSE: {errors['theta_rmse_deg']:.3f} deg\n"
        f"- Alpha RMSE: {errors['alpha_rmse_deg']:.3f} deg\n"
        f"- Theta-rate RMSE: {errors['theta_dot_rmse_deg_s']:.3f} deg/s\n"
        f"- Alpha-rate RMSE: {errors['alpha_dot_rmse_deg_s']:.3f} deg/s\n"
        f"- Maximum hardware |theta|: {summary['hardware_extrema']['maximum_absolute_theta_deg']:.3f} deg\n"
        f"- Maximum hardware alpha deviation from down: {summary['hardware_extrema']['maximum_alpha_deviation_from_down_deg']:.3f} deg\n\n"
        "## Interpretation\n\n"
        "The error is compared with the development trials only as context. No numerical acceptance "
        "threshold was defined before this held-out result was observed, so this report does not create "
        "a post-hoc pass/fail rule. Review the waveform and the development-envelope comparison in "
        "`validation_summary.json` before the documented model decision.\n"
    )
    (output / "VALIDATION_REVIEW.md").write_text(review, encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Validation artifacts saved: {output}")


if __name__ == "__main__":
    main()
