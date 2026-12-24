"""Plot matched-seed V8/V16 checkpoint-selection results."""

from pathlib import Path
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "training_runs" / "v16_supported_finetune_pilot_120k_20261115"
SUMMARY = RUN / "checkpoint_selection" / "summary.csv"
OUTPUT = RUN / "checkpoint_selection" / "v8_vs_v16_step030k.png"


with SUMMARY.open(newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))


def row(checkpoint, condition):
    return next(
        item
        for item in rows
        if item["checkpoint"] == checkpoint and item["condition"] == condition
    )


series = [
    ("V8 nominal", row("v8_source", "nominal"), "#6c757d"),
    ("V16-30k nominal", row("v16_step_030k", "nominal"), "#1479c9"),
    ("V8 randomized", row("v8_source", "randomized"), "#adb5bd"),
    ("V16-30k randomized", row("v16_step_030k", "randomized"), "#58a6e7"),
]

panels = [
    ("balance_time_mean_s", "Mean balance time (s)", False),
    ("max_abs_theta_mean_deg", "Mean maximum |theta| (deg)", True),
    ("post_swing_alpha_dot_rms_mean_deg_s", "Post-swing alpha-dot RMS (deg/s)", True),
    ("post_swing_action_delta_rms_mean", "Post-swing action-delta RMS", True),
]

figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
for axis, (key, title, lower_better) in zip(axes.flat, panels):
    values = [float(item[key]) for _, item, _ in series]
    bars = axis.bar(
        [label for label, _, _ in series],
        values,
        color=[color for _, _, color in series],
    )
    axis.set_title(title + (" (lower is better)" if lower_better else ""))
    axis.grid(axis="y", alpha=0.25)
    axis.tick_params(axis="x", rotation=20)
    for label in axis.get_xticklabels():
        label.set_horizontalalignment("right")
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3g}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

figure.suptitle(
    "V8 source vs V16 30k candidate — matched downward-start evaluations",
    fontsize=14,
)
figure.savefig(OUTPUT, dpi=180)
plt.close(figure)
print(OUTPUT)
