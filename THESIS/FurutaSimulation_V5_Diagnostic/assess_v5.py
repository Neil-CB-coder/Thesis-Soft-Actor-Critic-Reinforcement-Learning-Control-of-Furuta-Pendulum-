"""Report whether a short V5 run has earned a longer training run."""

import argparse
import csv
from pathlib import Path


def as_float(row, name):
    return float(row[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory")
    args = parser.parse_args()
    run_dir = Path(args.run_directory).resolve()
    history = run_dir / "evaluation_history.csv"
    with history.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise SystemExit("No evaluation rows are available yet")

    row = rows[-1]
    step = int(row["global_step"])
    success = as_float(row, "swing_up_success_rate_pct")
    balance = as_float(row, "balance_time_mean_s")
    closest = as_float(row, "closest_approach_mean_deg")
    hard_limit = as_float(row, "theta_limit_activation_rate_pct")
    guard_episodes = as_float(row, "theta_guard_episode_rate_pct")

    print(f"step={step}")
    print(f"downward_swing_up_success_pct={success:.2f}")
    print(f"downward_balance_time_mean_s={balance:.3f}")
    print(f"downward_closest_approach_mean_deg={closest:.2f}")
    print(f"theta_limit_activation_pct={hard_limit:.2f}")
    print(f"theta_guard_episode_pct={guard_episodes:.2f}")

    failures = []
    if hard_limit > 5.0:
        failures.append("hard arm-limit activation exceeds 5%")
    if step >= 40_000 and success <= 0.0 and closest >= 65.0:
        failures.append(
            "by 40k, the policy has neither swung up nor improved the V4 "
            "75-degree closest approach by at least 10 degrees"
        )
    if step >= 80_000 and success < 10.0:
        failures.append("by 80k, deterministic downward success is below 10%")
    if step >= 120_000 and (success < 30.0 or balance < 0.5):
        failures.append(
            "at 120k, success is below 30% or mean balance is below 0.5 s"
        )

    if failures:
        print("recommendation=STOP_AND_DIAGNOSE")
        for failure in failures:
            print(f"reason={failure}")
    else:
        print("recommendation=CONTINUE_DIAGNOSTIC")
        print("reason=all acceptance gates reached so far")


if __name__ == "__main__":
    main()
