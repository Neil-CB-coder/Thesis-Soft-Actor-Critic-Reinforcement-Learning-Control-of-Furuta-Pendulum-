import csv
import json
import math
import statistics
from pathlib import Path


def load_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(row, name):
    return float(row[name])


def unwrap(values):
    if not values:
        return []
    out = [values[0]]
    for value in values[1:]:
        delta = value - out[-1]
        while delta > 180.0:
            value -= 360.0
            delta = value - out[-1]
        while delta < -180.0:
            value += 360.0
            delta = value - out[-1]
        out.append(value)
    return out


def time_sum(rows, mask):
    total = 0.0
    for i in range(1, len(rows)):
        if mask[i]:
            total += f(rows[i], "host_elapsed_s") - f(rows[i - 1], "host_elapsed_s")
    return total


def summarize(path: Path):
    rows = load_csv(path)
    times = [f(r, "host_elapsed_s") for r in rows]
    theta = [f(r, "theta_deg") for r in rows]
    alpha = [f(r, "alpha_deg") for r in rows]
    theta_dot = [f(r, "theta_dot_deg_s") for r in rows]
    alpha_dot = [f(r, "alpha_dot_deg_s") for r in rows]
    pwm = [f(r, "requested_pwm") for r in rows]
    action = [f(r, "policy_action") for r in rows]
    alpha_unwrapped = unwrap(alpha)
    sign_reversals = 0
    previous_sign = 0
    for value in pwm:
        sign = (value > 0) - (value < 0)
        if sign:
            if previous_sign and sign != previous_sign:
                sign_reversals += 1
            previous_sign = sign
    upright = [abs(a) <= 10.0 and abs(ad) <= 20.0 for a, ad in zip(alpha, alpha_dot)]
    centered = [u and abs(t) <= 15.0 and abs(td) <= 30.0 for u, t, td in zip(upright, theta, theta_dot)]
    upright_angle_only = [abs(a) <= 10.0 for a in alpha]
    swing_indices = [i for i, ok in enumerate(upright_angle_only) if ok]
    swing_time = times[swing_indices[0]] if swing_indices else None
    stabilization_time = None
    if upright[-1]:
        start = len(upright) - 1
        while start > 0 and upright[start - 1]:
            start -= 1
        stabilization_time = times[start]
    total_alpha_travel = sum(abs(alpha_unwrapped[i] - alpha_unwrapped[i - 1]) for i in range(1, len(alpha_unwrapped)))
    return {
        "file": path.name,
        "samples": len(rows),
        "duration_s": times[-1] if times else 0.0,
        "theta_min_deg": min(theta),
        "theta_max_deg": max(theta),
        "theta_end_deg": theta[-1],
        "theta_negative_pct": 100.0 * sum(t < 0 for t in theta) / len(theta),
        "max_abs_theta_dot_deg_s": max(map(abs, theta_dot)),
        "max_abs_alpha_dot_deg_s": max(map(abs, alpha_dot)),
        "alpha_net_turns": (alpha_unwrapped[-1] - alpha_unwrapped[0]) / 360.0,
        "alpha_total_travel_turns": total_alpha_travel / 360.0,
        "mean_abs_pwm": sum(map(abs, pwm)) / len(pwm),
        "pwm_saturation_pct": 100.0 * sum(abs(v) >= 250 for v in pwm) / len(pwm),
        "pwm_positive_pct": 100.0 * sum(v > 0 for v in pwm) / len(pwm),
        "pwm_negative_pct": 100.0 * sum(v < 0 for v in pwm) / len(pwm),
        "pwm_sign_reversals": sign_reversals,
        "mean_abs_action": sum(map(abs, action)) / len(action),
        "swing_up_time_s": swing_time,
        "swing_up_success": swing_time is not None,
        "stable_at_end": upright[-1],
        "stabilization_time_s": stabilization_time,
        "upright_stable_time_s": time_sum(rows, upright),
        "centered_stable_time_s": time_sum(rows, centered),
        "upright_stable_occupancy_pct": 100.0 * sum(upright) / len(upright),
        "centered_stable_occupancy_pct": 100.0 * sum(centered) / len(centered),
    }


v10_dir = Path(r"C:\Users\Neil Christian\Desktop\V10 Hardware Logs")
v8_file = Path(r"C:\Users\Neil Christian\Desktop\Furuta V8 Complete Package 2026-09-13\HARDWARE_DEPLOYMENT\hardware_logs\commissioning_20260930_111747.csv")
results = [summarize(p) for p in sorted(v10_dir.glob("commissioning_*.csv"))]
results.append(summarize(v8_file))
print(json.dumps(results, indent=2))

baseline_dir = Path(r"C:\Users\Neil Christian\Desktop\Furuta V8 Complete Package 2026-09-13\HARDWARE_DEPLOYMENT\hardware_logs\Baseline Tests")
baseline = [summarize(p) for p in sorted(baseline_dir.glob("commissioning_*.csv"))]
for row in baseline:
    if row["duration_s"] >= 9.9:
        row["termination_inferred"] = "duration_complete"
    elif max(abs(row["theta_min_deg"]), abs(row["theta_max_deg"])) >= 99.0:
        row["termination_inferred"] = "software_theta_limit"
    else:
        row["termination_inferred"] = "early_stop_or_other"
print("BASELINE")
print(json.dumps(baseline, indent=2))

def finite(values):
    return [v for v in values if v is not None]

def mean(values):
    values = finite(values)
    return sum(values) / len(values) if values else None

aggregate = {
    "episodes": len(baseline),
    "swing_up_successes": sum(r["swing_up_success"] for r in baseline),
    "swing_up_success_rate_pct": 100.0 * sum(r["swing_up_success"] for r in baseline) / len(baseline),
    "swing_up_time_mean_successes_s": mean([r["swing_up_time_s"] for r in baseline]),
    "stable_at_end_episodes": sum(r["stable_at_end"] for r in baseline),
    "stabilization_time_mean_completed_s": mean([r["stabilization_time_s"] for r in baseline]),
    "balance_time_mean_all_s": mean([r["upright_stable_time_s"] for r in baseline]),
    "centered_balance_time_mean_all_s": mean([r["centered_stable_time_s"] for r in baseline]),
    "theta_limit_inferred_count": sum(r["termination_inferred"] == "software_theta_limit" for r in baseline),
    "duration_complete_count": sum(r["termination_inferred"] == "duration_complete" for r in baseline),
    "early_stop_or_other_count": sum(r["termination_inferred"] == "early_stop_or_other" for r in baseline),
    "max_abs_theta_across_trials_deg": max(max(abs(r["theta_min_deg"]), abs(r["theta_max_deg"])) for r in baseline),
    "mean_abs_pwm_across_trials": mean([r["mean_abs_pwm"] for r in baseline]),
    "mean_pwm_saturation_pct": mean([r["pwm_saturation_pct"] for r in baseline]),
}
print("AGGREGATE")
print(json.dumps(aggregate, indent=2))

def interval_metrics(path, angle_limit, velocity_limit=None):
    rows = load_csv(path)
    times = [f(r, "host_elapsed_s") for r in rows]
    alpha = [f(r, "alpha_deg") for r in rows]
    alpha_dot = [f(r, "alpha_dot_deg_s") for r in rows]
    mask = []
    for a, ad in zip(alpha, alpha_dot):
        ok = abs(a) <= angle_limit
        if velocity_limit is not None:
            ok = ok and abs(ad) <= velocity_limit
        mask.append(ok)
    total = time_sum(rows, mask)
    longest = 0.0
    current_start = None
    for i, ok in enumerate(mask):
        if ok and current_start is None:
            current_start = i
        if current_start is not None and (not ok or i == len(mask) - 1):
            end = i if ok and i == len(mask) - 1 else i - 1
            start_time = times[current_start]
            end_time = times[end]
            longest = max(longest, end_time - start_time + 0.01)
            current_start = None
    return total, longest

windows = []
for path in sorted(baseline_dir.glob("commissioning_*.csv")):
    row = {"file": path.name}
    for limit in (10, 15, 20):
        total, longest = interval_metrics(path, limit)
        row[f"angle_within_{limit}_total_s"] = total
        row[f"angle_within_{limit}_longest_s"] = longest
    total, longest = interval_metrics(path, 10, 20)
    row["strict_stable_total_s"] = total
    row["strict_stable_longest_s"] = longest
    windows.append(row)
print("BALANCE_WINDOWS")
print(json.dumps(windows, indent=2))

window_fields = [
    "angle_within_10_total_s",
    "angle_within_10_longest_s",
    "angle_within_15_total_s",
    "angle_within_15_longest_s",
    "angle_within_20_total_s",
    "angle_within_20_longest_s",
    "strict_stable_total_s",
    "strict_stable_longest_s",
]
window_aggregate = {}
for field in window_fields:
    values = [float(row[field]) for row in windows]
    window_aggregate[field] = {
        "mean": statistics.mean(values),
        "std_population": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
    }

print("BALANCE_WINDOWS_AGGREGATE")
print(json.dumps(window_aggregate, indent=2))
