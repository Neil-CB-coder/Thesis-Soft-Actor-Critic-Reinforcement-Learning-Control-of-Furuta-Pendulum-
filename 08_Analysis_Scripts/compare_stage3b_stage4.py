import csv
import html
import json
from pathlib import Path


PACKAGE = Path(r"C:\Users\Neil Christian\Desktop\Furuta V8 Complete Package 2026-09-13")
LOG_DIR = PACKAGE / "HARDWARE_DEPLOYMENT" / "hardware_logs"
OUT = Path(r"C:\Users\Neil Christian\Documents\Codex\2026-09-03\i-w")

RUNS = {
    "Stage 3B (PWM 200)": LOG_DIR / "commissioning_20260930_113123.csv",
    "Stage 4 (PWM 255)": LOG_DIR / "commissioning_20260930_111747.csv",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def first_time(time, flags):
    return next((t for t, flag in zip(time, flags) if flag), None)


def summarize(path):
    rows = read_csv(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))

    def values(name):
        return [float(row[name]) for row in rows]

    time = values("host_elapsed_s")
    theta = values("theta_deg")
    alpha = values("alpha_deg")
    theta_dot = values("theta_dot_deg_s")
    alpha_dot = values("alpha_dot_deg_s")
    pwm = values("applied_pwm")
    requested = values("requested_pwm")
    action = values("policy_action")
    abs_alpha = [abs(v) for v in alpha]
    abs_theta = [abs(v) for v in theta]
    limit = int(meta["configuration"]["commissioning_pwm_limit"])
    hz = float(meta["configuration"]["control_hz"])

    nonzero_signs = [1 if v > 0 else -1 for v in pwm if v != 0]
    reversal_count = sum(a != b for a, b in zip(nonzero_signs, nonzero_signs[1:]))
    reversal_times = []
    previous_sign = None
    for t, value in zip(time, pwm):
        if value == 0:
            continue
        sign = 1 if value > 0 else -1
        if previous_sign is not None and sign != previous_sign:
            reversal_times.append(t)
        previous_sign = sign

    upright = [v <= 10.0 for v in abs_alpha]
    stable = [a <= 10.0 and abs(ad) <= 20.0 for a, ad in zip(abs_alpha, alpha_dot)]
    closest_i = min(range(len(rows)), key=lambda i: abs_alpha[i])
    max_theta_i = max(range(len(rows)), key=lambda i: abs_theta[i])

    result = {
        "samples": len(rows),
        "duration_s": time[-1],
        "termination_reason": meta["termination_reason"],
        "pwm_limit": limit,
        "theta_limit_deg": meta["configuration"]["software_theta_limit_deg"],
        "first_above_horizontal_s": first_time(time, [v <= 90.0 for v in abs_alpha]),
        "first_within_30deg_s": first_time(time, [v <= 30.0 for v in abs_alpha]),
        "first_within_10deg_s": first_time(time, upright),
        "closest_upright_deg": abs_alpha[closest_i],
        "closest_upright_time_s": time[closest_i],
        "upright_time_s": sum(upright) / hz,
        "strict_stable_time_s": sum(stable) / hz,
        "max_abs_theta_deg": abs_theta[max_theta_i],
        "max_abs_theta_time_s": time[max_theta_i],
        "final_theta_deg": theta[-1],
        "final_alpha_deg": alpha[-1],
        "max_abs_theta_dot_deg_s": max(abs(v) for v in theta_dot),
        "max_abs_alpha_dot_deg_s": max(abs(v) for v in alpha_dot),
        "mean_abs_action": sum(abs(v) for v in action) / len(action),
        "requested_pwm_range": [int(min(requested)), int(max(requested))],
        "applied_pwm_range": [int(min(pwm)), int(max(pwm))],
        "pwm_saturation_pct": 100.0 * sum(abs(v) >= limit for v in pwm) / len(pwm),
        "pwm_reversal_count": reversal_count,
        "first_pwm_reversal_times_s": reversal_times[:8],
        "fault_values": sorted({int(float(row["fault"])) for row in rows}),
    }
    return rows, result


all_rows = {}
summary = {}
for label, path in RUNS.items():
    rows, metrics = summarize(path)
    all_rows[label] = rows
    summary[label] = metrics

(OUT / "stage3b_vs_stage4_summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)

width, height = 1200, 1050
left, right, top, bottom = 95, 35, 75, 70
gap = 38
panel_height = (height - top - bottom - 3 * gap) / 4
plot_width = width - left - right
xmax = 4.0
panels = [
    ("Theta (deg)", "theta_deg", -105.0, 105.0),
    ("|Alpha| (deg): 0 upright", "alpha_deg", 0.0, 180.0),
    ("Alpha velocity (deg/s)", "alpha_dot_deg_s", -750.0, 750.0),
    ("Applied PWM", "applied_pwm", -260.0, 260.0),
]
colors = {"Stage 3B (PWM 200)": "#d97706", "Stage 4 (PWM 255)": "#2563eb"}

svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
    '<rect width="100%" height="100%" fill="white"/>',
    '<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#111827}.grid{stroke:#d1d5db;stroke-width:1}.trace{fill:none;stroke-width:2.0}</style>',
    '<text x="600" y="32" text-anchor="middle" font-size="22" font-weight="600">Stage 3B versus Stage 4 hardware</text>',
]
legend_x = 710
for label in RUNS:
    color = colors[label]
    svg.append(f'<line x1="{legend_x}" y1="53" x2="{legend_x+32}" y2="53" stroke="{color}" stroke-width="4"/>')
    svg.append(f'<text x="{legend_x+40}" y="58" font-size="13">{html.escape(label)}</text>')
    legend_x += 205

for panel_index, (ylabel, field, ymin, ymax) in enumerate(panels):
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
        svg.append(f'<line class="grid" x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y1:.1f}"/>')
        if panel_index == 3:
            svg.append(f'<text x="{xx:.1f}" y="{y1+20:.1f}" text-anchor="middle" font-size="12">{fraction*xmax:.1f}</text>')
    svg.append(f'<text x="22" y="{(y0+y1)/2:.1f}" text-anchor="middle" font-size="13" transform="rotate(-90 22 {(y0+y1)/2:.1f})">{html.escape(ylabel)}</text>')
    for label, rows in all_rows.items():
        points = []
        for row in rows:
            t = float(row["host_elapsed_s"])
            value = float(row[field])
            if field == "alpha_deg":
                value = abs(value)
            xx = left + (t / xmax) * plot_width
            clipped = min(max(value, ymin), ymax)
            yy = y1 - ((clipped - ymin) / (ymax - ymin)) * panel_height
            points.append(f"{xx:.2f},{yy:.2f}")
        svg.append(f'<polyline class="trace" stroke="{colors[label]}" points="{" ".join(points)}"/>')

svg.append(f'<text x="{left + plot_width/2:.1f}" y="{height-22}" text-anchor="middle" font-size="14">Time (s)</text>')
svg.append('</svg>')
(OUT / "stage3b_vs_stage4.svg").write_text("\n".join(svg), encoding="utf-8")

print(json.dumps(summary, indent=2))
print(OUT / "stage3b_vs_stage4.svg")
