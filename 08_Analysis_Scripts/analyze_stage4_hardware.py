import csv
import html
import json
import math
from pathlib import Path


PACKAGE = Path(r"C:\Users\Neil Christian\Desktop\Furuta V8 Complete Package 2026-09-13")
HW_PATH = PACKAGE / "HARDWARE_DEPLOYMENT" / "hardware_logs" / "commissioning_20260930_111747.csv"
SIM_PATH = PACKAGE / "training_runs" / "v8_cem_seeded_20260913" / "evaluations" / "evaluation_step_000260000_steps.csv"
SIM_SUMMARY_PATH = SIM_PATH.with_name("evaluation_step_000260000_summary.json")
OUT = Path(r"C:\Users\Neil Christian\Documents\Codex\2026-09-03\i-w")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


hw_rows = read_csv(HW_PATH)
sim_rows = [
    row for row in read_csv(SIM_PATH)
    if int(row["episode"]) == 1 and float(row["time_s"]) <= 4.01
]
hw_meta = json.loads(HW_PATH.with_suffix(".json").read_text(encoding="utf-8"))
sim_summary = json.loads(SIM_SUMMARY_PATH.read_text(encoding="utf-8"))


def hw(name):
    return [float(row[name]) for row in hw_rows]


time = hw("host_elapsed_s")
theta = hw("theta_deg")
alpha = hw("alpha_deg")
alpha_abs = [abs(value) for value in alpha]
theta_dot = hw("theta_dot_deg_s")
alpha_dot = hw("alpha_dot_deg_s")
applied_pwm = hw("applied_pwm")
requested_pwm = hw("requested_pwm")
policy_action = hw("policy_action")

upright = [value <= 10.0 for value in alpha_abs]
stable = [a <= 10.0 and abs(ad) <= 20.0 for a, ad in zip(alpha_abs, alpha_dot)]
swing_up_time = next((t for t, flag in zip(time, upright) if flag), None)

stabilization_time = None
if stable[-1]:
    index = len(stable) - 1
    while index > 0 and stable[index - 1]:
        index -= 1
    stabilization_time = time[index]

dt = 1.0 / float(hw_meta["configuration"]["control_hz"])
balance_time = sum(stable) * dt
upright_time = sum(upright) * dt

longest_stable_samples = 0
current = 0
for flag in stable:
    if flag:
        current += 1
        longest_stable_samples = max(longest_stable_samples, current)
    else:
        current = 0

signs = [1 if value > 0 else -1 for value in applied_pwm if value != 0]
sign_changes = sum(a != b for a, b in zip(signs, signs[1:]))

closest_index = min(range(len(alpha_abs)), key=alpha_abs.__getitem__)
max_theta_index = max(range(len(theta)), key=lambda i: abs(theta[i]))

metrics = {
    "hardware_stage4": {
        "samples": len(hw_rows),
        "recorded_duration_s": time[-1],
        "termination_reason": hw_meta["termination_reason"],
        "swing_up_success_10deg": swing_up_time is not None,
        "swing_up_time_s": swing_up_time,
        "stable_at_end": stable[-1],
        "stabilization_time_s": stabilization_time,
        "cumulative_balance_time_s": balance_time,
        "cumulative_upright_time_s": upright_time,
        "longest_continuous_stable_time_s": longest_stable_samples * dt,
        "closest_approach_deg": alpha_abs[closest_index],
        "closest_approach_time_s": time[closest_index],
        "max_abs_theta_deg": abs(theta[max_theta_index]),
        "max_abs_theta_time_s": time[max_theta_index],
        "max_abs_theta_dot_deg_s": max(abs(value) for value in theta_dot),
        "max_abs_alpha_dot_deg_s": max(abs(value) for value in alpha_dot),
        "mean_abs_requested_action": sum(abs(value) for value in policy_action) / len(policy_action),
        "requested_pwm_range": [int(min(requested_pwm)), int(max(requested_pwm))],
        "applied_pwm_range": [int(min(applied_pwm)), int(max(applied_pwm))],
        "applied_pwm_sign_changes": sign_changes,
        "fault_values": sorted({int(float(row["fault"])) for row in hw_rows}),
    },
    "simulation_step260000_mean": {
        "swing_up_success_rate_pct": sim_summary["swing_up_success_rate_pct"],
        "swing_up_time_mean_s": sim_summary["swing_up_time_mean_s"],
        "stabilization_time_mean_s": sim_summary["stabilization_time_mean_s"],
        "max_abs_theta_mean_deg": sim_summary["max_abs_theta_mean_deg"],
        "max_abs_theta_max_deg": sim_summary["max_abs_theta_max_deg"],
        "closest_approach_mean_deg": sim_summary["closest_approach_mean_deg"],
        "mean_abs_requested_action": sim_summary["mean_abs_requested_action"],
    },
}

(OUT / "stage4_hardware_vs_simulation_summary.json").write_text(
    json.dumps(metrics, indent=2), encoding="utf-8"
)

sim_time = [float(row["time_s"]) for row in sim_rows]
sim_theta = [float(row["theta_deg"]) for row in sim_rows]
sim_alpha_abs = [abs(float(row["alpha_error_deg"])) for row in sim_rows]
sim_alpha_dot = [math.degrees(float(row["alpha_dot_rad_s"])) for row in sim_rows]
sim_pwm = [float(row["applied_pwm"]) for row in sim_rows]

width, height = 1200, 1050
left, right, top, bottom = 95, 35, 75, 70
gap = 38
panel_height = (height - top - bottom - 3 * gap) / 4
plot_width = width - left - right
xmax = 4.0

panels = [
    ("Theta (deg)", (time, theta), (sim_time, sim_theta), -105.0, 105.0),
    ("|Alpha| (deg): 0 upright, 180 down", (time, alpha_abs), (sim_time, sim_alpha_abs), 0.0, 180.0),
    ("Alpha velocity (deg/s)", (time, alpha_dot), (sim_time, sim_alpha_dot), -950.0, 950.0),
    ("Applied PWM", (time, applied_pwm), (sim_time, sim_pwm), -260.0, 260.0),
]

svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
    '<rect width="100%" height="100%" fill="white"/>',
    '<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#111827}.grid{stroke:#d1d5db;stroke-width:1}.trace{fill:none;stroke-width:2.0}</style>',
    '<text x="600" y="32" text-anchor="middle" font-size="22" font-weight="600">Stage 4 hardware versus MuJoCo step-260000 rollout</text>',
    '<line x1="710" y1="53" x2="742" y2="53" stroke="#dc2626" stroke-width="4"/><text x="750" y="58" font-size="13">Hardware</text>',
    '<line x1="865" y1="53" x2="897" y2="53" stroke="#2563eb" stroke-width="4"/><text x="905" y="58" font-size="13">MuJoCo episode 1</text>',
]

for panel_index, (ylabel, hardware_series, simulation_series, ymin, ymax) in enumerate(panels):
    y0 = top + panel_index * (panel_height + gap)
    y1 = y0 + panel_height
    svg.append(f'<rect x="{left}" y="{y0:.1f}" width="{plot_width}" height="{panel_height:.1f}" fill="#f9fafb" stroke="#9ca3af"/>')
    for tick_index in range(5):
        fraction = tick_index / 4
        yy = y1 - fraction * panel_height
        value = ymin + fraction * (ymax - ymin)
        svg.append(f'<line class="grid" x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}"/>')
        svg.append(f'<text x="{left-10}" y="{yy+5:.1f}" text-anchor="end" font-size="12">{value:.0f}</text>')
    for tick_index in range(9):
        fraction = tick_index / 8
        xx = left + fraction * plot_width
        value = fraction * xmax
        svg.append(f'<line class="grid" x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y1:.1f}"/>')
        if panel_index == 3:
            svg.append(f'<text x="{xx:.1f}" y="{y1+20:.1f}" text-anchor="middle" font-size="12">{value:.1f}</text>')
    svg.append(f'<text x="22" y="{(y0+y1)/2:.1f}" text-anchor="middle" font-size="13" transform="rotate(-90 22 {(y0+y1)/2:.1f})">{html.escape(ylabel)}</text>')
    for color, (times, values) in (("#dc2626", hardware_series), ("#2563eb", simulation_series)):
        points = []
        for time_value, value in zip(times, values):
            if time_value > xmax:
                break
            xx = left + (time_value / xmax) * plot_width
            clipped = min(max(value, ymin), ymax)
            yy = y1 - ((clipped - ymin) / (ymax - ymin)) * panel_height
            points.append(f"{xx:.2f},{yy:.2f}")
        svg.append(f'<polyline class="trace" stroke="{color}" points="{" ".join(points)}"/>')
    if swing_up_time is not None:
        xx = left + (swing_up_time / xmax) * plot_width
        svg.append(f'<line x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y1:.1f}" stroke="#059669" stroke-width="1.5" stroke-dasharray="6 4"/>')

svg.append(f'<text x="{left + plot_width/2:.1f}" y="{height-22}" text-anchor="middle" font-size="14">Time (s)</text>')
svg.append('</svg>')
(OUT / "stage4_hardware_vs_simulation.svg").write_text("\n".join(svg), encoding="utf-8")

print(json.dumps(metrics, indent=2))
print(OUT / "stage4_hardware_vs_simulation.svg")
