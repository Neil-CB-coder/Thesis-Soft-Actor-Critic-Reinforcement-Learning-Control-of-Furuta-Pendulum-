import csv
import json
import math
from pathlib import Path


PACKAGE = Path(r"C:\Users\Neil Christian\Desktop\Furuta V8 Complete Package 2026-09-13")
LOG_DIR = PACKAGE / "HARDWARE_DEPLOYMENT" / "hardware_logs"
ROOT = Path(r"C:\Users\Neil Christian\Documents\Codex\2026-09-03\i-w")
RUNS = {
    "stage4_baseline": LOG_DIR / "commissioning_20260930_111747.csv",
    "stage4b_slew25": LOG_DIR / "commissioning_20261002_152615.csv",
}


def wrap_pi(value):
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def sign_changes(values):
    signs = [1 if value > 0 else -1 for value in values if value != 0]
    return sum(a != b for a, b in zip(signs, signs[1:]))


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize(label, path):
    rows = read(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))

    def f(name, default=None):
        if name not in rows[0] and default is not None:
            return [default for _ in rows]
        return [float(row[name]) for row in rows]

    t = f("host_elapsed_s")
    theta = f("theta_deg")
    alpha = f("alpha_deg")
    alpha_rad = f("alpha_rad")
    alpha_dot = f("alpha_dot_deg_s")
    policy = f("policy_action")
    command = f("command_action", 0.0) if "command_action" in rows[0] else policy
    requested = f("requested_pwm")
    capture = [row.get("capture_slew_active", "False").lower() == "true" for row in rows]

    unwrapped = [alpha_rad[0]]
    for previous, current in zip(alpha_rad, alpha_rad[1:]):
        unwrapped.append(unwrapped[-1] + wrap_pi(current - previous))
    unwrapped_deg = [math.degrees(value) for value in unwrapped]

    upright = [abs(value) <= 10.0 for value in alpha]
    first_upright_i = next((i for i, flag in enumerate(upright) if flag), None)
    closest_i = min(range(len(rows)), key=lambda i: abs(alpha[i]))
    max_theta_i = max(range(len(rows)), key=lambda i: abs(theta[i]))
    max_alpha_dot_i = max(range(len(rows)), key=lambda i: abs(alpha_dot[i]))
    altered = [abs(a - b) > 1e-9 for a, b in zip(policy, command)]

    capture_segments = []
    segment_start = None
    for index, active in enumerate(capture + [False]):
        if active and segment_start is None:
            segment_start = index
        elif not active and segment_start is not None:
            end = index - 1
            capture_segments.append({
                "start_s": t[segment_start],
                "end_s": t[end],
                "duration_s": t[end] - t[segment_start] + 0.01,
                "start_alpha_deg": alpha[segment_start],
                "end_alpha_deg": alpha[end],
                "peak_abs_alpha_dot_deg_s": max(abs(v) for v in alpha_dot[segment_start:end + 1]),
            })
            segment_start = None

    return {
        "label": label,
        "samples": len(rows),
        "duration_s": t[-1],
        "termination_reason": meta["termination_reason"],
        "first_upright_time_s": None if first_upright_i is None else t[first_upright_i],
        "closest_upright_deg": abs(alpha[closest_i]),
        "closest_upright_time_s": t[closest_i],
        "upright_samples": sum(upright),
        "max_abs_theta_deg": abs(theta[max_theta_i]),
        "max_abs_theta_time_s": t[max_theta_i],
        "final_theta_deg": theta[-1],
        "final_alpha_deg": alpha[-1],
        "max_abs_alpha_dot_deg_s": abs(alpha_dot[max_alpha_dot_i]),
        "max_abs_alpha_dot_time_s": t[max_alpha_dot_i],
        "unwrapped_alpha_travel_deg": unwrapped_deg[-1] - unwrapped_deg[0],
        "unwrapped_alpha_range_deg": [min(unwrapped_deg), max(unwrapped_deg)],
        "approx_net_revolutions": (unwrapped_deg[-1] - unwrapped_deg[0]) / 360.0,
        "policy_sign_changes": sign_changes(policy),
        "command_sign_changes": sign_changes(command),
        "requested_pwm_range": [int(min(requested)), int(max(requested))],
        "capture_active_samples": sum(capture),
        "capture_altered_samples": sum(altered),
        "capture_segments": capture_segments,
        "fault_values": sorted({int(float(row["fault"])) for row in rows}),
    }


summary = {name: summarize(name, path) for name, path in RUNS.items()}

# Determine whether the successful baseline ever remains both near upright and
# slow enough to justify engaging a separate capture modifier.
baseline_rows = read(RUNS["stage4_baseline"])
capture_gate_windows = {}
for velocity_limit in (20.0, 50.0, 100.0, 150.0, 200.0):
    longest = current = 0
    first_index = None
    for index, row in enumerate(baseline_rows):
        eligible = (
            abs(float(row["alpha_deg"])) <= 10.0
            and abs(float(row["alpha_dot_deg_s"])) <= velocity_limit
        )
        if eligible:
            current += 1
            if first_index is None:
                first_index = index
            longest = max(longest, current)
        else:
            current = 0
    capture_gate_windows[f"alpha_dot_le_{velocity_limit:g}_deg_s"] = {
        "eligible_samples": sum(
            abs(float(row["alpha_deg"])) <= 10.0
            and abs(float(row["alpha_dot_deg_s"])) <= velocity_limit
            for row in baseline_rows
        ),
        "longest_continuous_s": longest / 100.0,
        "first_eligible_s": (
            None if first_index is None
            else float(baseline_rows[first_index]["host_elapsed_s"])
        ),
    }
summary["baseline_capture_gate_windows"] = capture_gate_windows
out = ROOT / "stage4b_failure_summary.json"
out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
print(out)
