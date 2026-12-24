import csv
import html
import json
from pathlib import Path


LOG_DIR = Path(
    r"C:\Users\Neil Christian\Desktop\Furuta V8 Complete Package 2026-09-13"
    r"\HARDWARE_DEPLOYMENT\hardware_logs"
)
OUT = Path(r"C:\Users\Neil Christian\Documents\Codex\2026-09-03\i-w")

RUNS = {
    "Stage 1 (+/-100 PWM, +/-30 deg)": LOG_DIR / "commissioning_20260930_110300.csv",
    "Stage 3 (+/-200 PWM, +/-75 deg)": LOG_DIR / "commissioning_20260930_110534.csv",
}


def load(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        raw = list(csv.DictReader(stream))
    def number(value):
        if value == "True":
            return 1.0
        if value == "False":
            return 0.0
        return float(value)
    numeric = {
        key: [number(row[key]) for row in raw]
        for key in raw[0]
    }
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return numeric, metadata


def sign_changes(values):
    signs = [1 if value > 0 else -1 for value in values if value != 0]
    return sum(a != b for a, b in zip(signs, signs[1:]))


summary = {}
loaded = {}
for label, path in RUNS.items():
    data, metadata = load(path)
    loaded[label] = data
    pwm_limit = float(metadata["configuration"]["commissioning_pwm_limit"])
    alpha_abs = [abs(value) for value in data["alpha_deg"]]
    summary[label] = {
        "samples": len(data["host_elapsed_s"]),
        "recorded_duration_s": data["host_elapsed_s"][-1],
        "termination_reason": metadata["termination_reason"],
        "theta_min_deg": min(data["theta_deg"]),
        "theta_max_deg": max(data["theta_deg"]),
        "theta_max_abs_deg": max(abs(value) for value in data["theta_deg"]),
        "closest_to_upright_deg": min(alpha_abs),
        "maximum_departure_from_down_deg": 180.0 - min(alpha_abs),
        "max_abs_theta_dot_deg_s": max(abs(value) for value in data["theta_dot_deg_s"]),
        "max_abs_alpha_dot_deg_s": max(abs(value) for value in data["alpha_dot_deg_s"]),
        "requested_pwm_min": int(min(data["requested_pwm"])),
        "requested_pwm_max": int(max(data["requested_pwm"])),
        "applied_pwm_min": int(min(data["applied_pwm"])),
        "applied_pwm_max": int(max(data["applied_pwm"])),
        "applied_pwm_sign_changes": sign_changes(data["applied_pwm"]),
        "requested_pwm_saturation_fraction": (
            sum(abs(value) >= pwm_limit for value in data["requested_pwm"])
            / len(data["requested_pwm"])
        ),
        "fault_values": sorted({int(value) for value in data["fault"]}),
    }

(OUT / "stage1_vs_stage3_corrected_summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)

width, height = 1200, 1050
left, right, top, bottom = 95, 35, 75, 70
gap = 38
panel_height = (height - top - bottom - 3 * gap) / 4
plot_width = width - left - right
xmax = max(max(data["host_elapsed_s"]) for data in loaded.values())
colors = ["#2563eb", "#dc2626"]

panels = [
    ("Theta (deg)", lambda d: d["theta_deg"], -80.0, 80.0),
    ("|Alpha| (deg): 0 upright, 180 down", lambda d: [abs(v) for v in d["alpha_deg"]], 0.0, 180.0),
    ("Alpha velocity (deg/s)", lambda d: d["alpha_dot_deg_s"], -500.0, 500.0),
    ("Applied PWM", lambda d: d["applied_pwm"], -210.0, 210.0),
]

svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
    '<rect width="100%" height="100%" fill="white"/>',
    '<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#111827}.grid{stroke:#d1d5db;stroke-width:1}.trace{fill:none;stroke-width:2.2}</style>',
    '<text x="600" y="32" text-anchor="middle" font-size="22" font-weight="600">Corrected hardware policy: Stage 1 versus Stage 3</text>',
]

legend_x = 690
for idx, label in enumerate(loaded):
    y = 53
    x = legend_x + idx * 235
    svg.append(f'<line x1="{x}" y1="{y}" x2="{x+30}" y2="{y}" stroke="{colors[idx]}" stroke-width="4"/>')
    svg.append(f'<text x="{x+38}" y="{y+5}" font-size="13">{html.escape(label.split(" (")[0])}</text>')

for panel_index, (ylabel, accessor, ymin, ymax) in enumerate(panels):
    y0 = top + panel_index * (panel_height + gap)
    y1 = y0 + panel_height
    svg.append(f'<rect x="{left}" y="{y0:.1f}" width="{plot_width}" height="{panel_height:.1f}" fill="#f9fafb" stroke="#9ca3af"/>')
    for tick_index in range(5):
        fraction = tick_index / 4
        yy = y1 - fraction * panel_height
        value = ymin + fraction * (ymax - ymin)
        svg.append(f'<line class="grid" x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}"/>')
        svg.append(f'<text x="{left-10}" y="{yy+5:.1f}" text-anchor="end" font-size="12">{value:.0f}</text>')
    for tick_index in range(6):
        fraction = tick_index / 5
        xx = left + fraction * plot_width
        value = fraction * xmax
        svg.append(f'<line class="grid" x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y1:.1f}"/>')
        if panel_index == 3:
            svg.append(f'<text x="{xx:.1f}" y="{y1+20:.1f}" text-anchor="middle" font-size="12">{value:.1f}</text>')
    svg.append(f'<text x="22" y="{(y0+y1)/2:.1f}" text-anchor="middle" font-size="13" transform="rotate(-90 22 {(y0+y1)/2:.1f})">{html.escape(ylabel)}</text>')
    for run_index, (_, data) in enumerate(loaded.items()):
        values = accessor(data)
        points = []
        for time_value, value in zip(data["host_elapsed_s"], values):
            xx = left + (time_value / xmax) * plot_width
            clipped = min(max(value, ymin), ymax)
            yy = y1 - ((clipped - ymin) / (ymax - ymin)) * panel_height
            points.append(f"{xx:.2f},{yy:.2f}")
        svg.append(f'<polyline class="trace" stroke="{colors[run_index]}" points="{" ".join(points)}"/>')

svg.append(f'<text x="{left + plot_width/2:.1f}" y="{height-22}" text-anchor="middle" font-size="14">Time (s)</text>')
svg.append('</svg>')
(OUT / "stage1_vs_stage3_corrected.svg").write_text("\n".join(svg), encoding="utf-8")

print(json.dumps(summary, indent=2))
print(OUT / "stage1_vs_stage3_corrected.svg")
