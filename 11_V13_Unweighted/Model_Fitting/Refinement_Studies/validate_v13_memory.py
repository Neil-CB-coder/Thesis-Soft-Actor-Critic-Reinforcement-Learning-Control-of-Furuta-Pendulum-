"""Evaluate the frozen V13 stiction-memory candidate on validation V2 once."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from v13_model_fit import fit_v13_model as base
from v13_model_refinement import fit_v13_memory as memory


DEFAULT_CANDIDATE = HERE / "results" / "memory_fit_20261115_143432"
DEFAULT_VALIDATION = Path(
    r"C:\Users\Neil Christian\Documents\Thesis 2026\Furuta Technical Archive"
    r"\11_V13_Unweighted\Hysteresis_Identification\Validation_V2\Hardware_Logs"
    r"\validation_v2_reserved_20261115_144524"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def window_mean(time: np.ndarray, values: np.ndarray, start: float, end: float) -> float:
    selected = (time >= start) & (time < end)
    if not np.any(selected):
        raise ValueError(f"empty validation window {start}-{end} s")
    return float(np.mean(values[selected]))


def validate(candidate: Path, validation: Path) -> Path:
    frozen = json.loads((candidate / "FROZEN_MANIFEST.json").read_text(encoding="utf-8"))
    for name, expected in frozen["artifacts"].items():
        path = candidate / name
        if not path.exists() or sha256(path) != expected.upper():
            raise ValueError(f"frozen artifact hash mismatch: {name}")

    metadata = json.loads((validation / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("profile") != "validation_v2_reserved":
        raise ValueError("record is not the reserved V2 validation profile")
    if not metadata.get("complete") or metadata.get("termination_reason") != "duration_complete":
        raise ValueError("validation record is incomplete")
    configuration = metadata.get("configuration", {})
    if configuration.get("frozen_candidate") != frozen["candidate"]:
        raise ValueError("validation record references a different candidate")
    if configuration.get("candidate_xml_sha256", "").upper() != frozen["artifacts"]["candidate.xml"].upper():
        raise ValueError("validation candidate XML hash does not match freeze manifest")
    if configuration.get("candidate_parameters_sha256", "").upper() != frozen["artifacts"]["parameters.json"].upper():
        raise ValueError("validation parameter hash does not match freeze manifest")

    trial = base.load_trial(validation / "trial.csv")
    parameters = json.loads((candidate / "parameters.json").read_text(encoding="utf-8"))
    simulator = memory.MemorySimulator(candidate / "candidate.xml", integration_dt_s=0.002)
    predicted = simulator.run(trial, parameters, delay_steps=0)
    metrics = base.rmse_metrics(trial, predicted)

    output = candidate / "validation_v2" / validation.name
    output.mkdir(parents=True, exist_ok=False)
    simulation_path = output / "validation_simulation.csv"
    with simulation_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "time_s",
                "hardware_theta_deg",
                "simulation_theta_deg",
                "hardware_alpha_deg",
                "simulation_alpha_deg",
                "applied_pwm",
            ]
        )
        for index in range(len(trial.time)):
            writer.writerow(
                [
                    trial.time[index],
                    math.degrees(trial.theta[index]),
                    math.degrees(predicted[index, 1]),
                    math.degrees(trial.alpha[index]),
                    math.degrees(predicted[index, 2]),
                    trial.pwm[index],
                ]
            )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(trial.time, np.degrees(trial.theta), label="Hardware")
    axes[0].plot(trial.time, np.degrees(predicted[:, 1]), label="Frozen MuJoCo model")
    axes[0].set_ylabel("theta (deg)")
    axes[0].legend()
    axes[1].plot(trial.time, np.degrees(trial.alpha), label="Hardware")
    axes[1].plot(trial.time, np.degrees(predicted[:, 2]), label="Frozen MuJoCo model")
    axes[1].set_ylabel("alpha (deg)")
    axes[1].set_xlabel("time (s)")
    figure.suptitle("V13 reserved validation V2")
    figure.tight_layout()
    figure.savefig(output / "validation_angles.png", dpi=160)
    plt.close(figure)

    stage_windows = (
        ("after_positive_85", 1.15, 1.55),
        ("after_negative_95", 2.05, 2.50),
        ("after_positive_65", 3.15, 3.60),
        ("after_negative_60", 4.25, 6.40),
        ("final_tail", 5.95, 6.45),
    )
    stages = []
    for name, start, end in stage_windows:
        hardware = math.degrees(window_mean(trial.time, trial.theta, start, end))
        simulation = math.degrees(window_mean(trial.time, predicted[:, 1], start, end))
        stages.append(
            {
                "stage": name,
                "window_s": [start, end],
                "hardware_theta_deg": hardware,
                "simulation_theta_deg": simulation,
                "theta_error_deg": simulation - hardware,
                "settled_sign_match": bool(
                    abs(hardware) < 1.0
                    or abs(simulation) < 1.0
                    or math.copysign(1.0, hardware) == math.copysign(1.0, simulation)
                ),
            }
        )

    development_reports = json.loads((candidate / "all_trial_rmse.json").read_text(encoding="utf-8"))
    identification = [
        item for item in development_reports if item["role"] == "actuator_memory_identification"
    ]
    metric_names = (
        "theta_rmse_deg",
        "alpha_rmse_deg",
        "theta_dot_rmse_deg_s",
        "alpha_dot_rmse_deg_s",
    )
    context = {}
    for metric in metric_names:
        values = np.asarray([float(item[metric]) for item in identification])
        context[metric] = {
            "validation": float(metrics[metric]),
            "development_mean": float(values.mean()),
            "development_maximum": float(values.max()),
            "validation_to_mean_ratio": float(metrics[metric] / values.mean()),
            "within_development_maximum": bool(metrics[metric] <= values.max()),
        }

    summary = {
        "candidate": frozen["candidate"],
        "validation_trial": validation.name,
        "validation_trial_sha256": sha256(validation / "trial.csv"),
        "validation_metadata_sha256": sha256(validation / "metadata.json"),
        "candidate_hashes_verified": True,
        "profile_complete": True,
        "metrics": metrics,
        "settled_theta_stages": stages,
        "development_context": context,
        "formal_acceptance": (
            "No preregistered numerical pass threshold exists. Make a documented "
            "engineering decision from waveform direction, residual theta, and "
            "development-error context without refitting."
        ),
    }
    (output / "validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    sign_failures = [item["stage"] for item in stages if not item["settled_sign_match"]]
    (output / "VALIDATION_REVIEW.md").write_text(
        "# V13 reserved validation V2 review\n\n"
        f"- Frozen candidate: `{frozen['candidate']}`\n"
        f"- Validation record: `{validation.name}`\n"
        "- Candidate hashes verified: yes\n"
        "- Profile completed without a reported fault: yes\n"
        f"- Theta RMSE: {metrics['theta_rmse_deg']:.3f} deg\n"
        f"- Alpha RMSE: {metrics['alpha_rmse_deg']:.3f} deg\n"
        f"- Theta-rate RMSE: {metrics['theta_dot_rmse_deg_s']:.3f} deg/s\n"
        f"- Alpha-rate RMSE: {metrics['alpha_dot_rmse_deg_s']:.3f} deg/s\n"
        f"- Settled-sign mismatches: {', '.join(sign_failures) if sign_failures else 'none'}\n\n"
        "No numerical pass threshold was registered before this record was observed. "
        "Use the waveform, settled-stage comparisons, and development-error context "
        "in `validation_summary.json` for the final documented model decision. Do not refit "
        "this frozen candidate using the validation record.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--validation", type=Path, default=DEFAULT_VALIDATION)
    arguments = parser.parse_args()
    validate(arguments.candidate.resolve(), arguments.validation.resolve())


if __name__ == "__main__":
    main()
