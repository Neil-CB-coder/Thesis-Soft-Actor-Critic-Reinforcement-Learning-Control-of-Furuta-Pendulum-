"""Create a compact baseline-versus-candidate deterministic validation report."""

import argparse
import json
from pathlib import Path

import numpy as np


def stats(result):
    balances = np.asarray(
        [row["balance_time_s"] for row in result["episodes_detail"]], dtype=float
    )
    return {
        "episodes": int(result["episodes"]),
        "success_rate_pct": float(result["swing_up_success_rate_pct"]),
        "theta_limit_rate_pct": float(result["theta_limit_rate_pct"]),
        "balance_mean_s": float(np.mean(balances)),
        "balance_std_s": float(np.std(balances, ddof=0)),
        "balance_min_s": float(np.min(balances)),
        "balance_max_s": float(np.max(balances)),
        "swing_up_time_mean_s": result["swing_up_time_mean_s"],
        "stabilization_time_mean_s": result["stabilization_time_mean_s"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    candidate = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    comparison = {}
    for condition in ("unweighted_v20", "weighted_v11"):
        comparison[condition] = {}
        for mode in ("downward", "upright"):
            base = stats(baseline["evaluations"][condition][mode])
            cand = stats(candidate["evaluations"][condition][mode])
            comparison[condition][mode] = {
                "baseline": base,
                "candidate": cand,
                "delta_balance_mean_s": cand["balance_mean_s"] - base["balance_mean_s"],
                "delta_success_rate_points": cand["success_rate_pct"] - base["success_rate_pct"],
                "delta_theta_limit_rate_points": cand["theta_limit_rate_pct"] - base["theta_limit_rate_pct"],
            }
    report = {
        "status": "STRICT_GATE_FAIL",
        "strict_gate_failure": "unweighted_v20 upright mean balance below 8 seconds",
        "safety_and_success_retained": all(
            value[mode]["candidate"]["success_rate_pct"] == 100.0
            and value[mode]["candidate"]["theta_limit_rate_pct"] == 0.0
            for value in comparison.values()
            for mode in ("downward", "upright")
        ),
        "total_candidate_episodes": int(candidate["total_episodes"]),
        "total_baseline_episodes": int(baseline["total_episodes"]),
        "comparison": comparison,
        "interpretation": (
            "The candidate retained perfect simulated capture and safety in both conditions. "
            "It slightly improved unweighted downward balance, preserved weighted performance, "
            "but reduced unweighted upright holding time and did not meet the 8-second strict gate."
        ),
        "hardware_status": "not approved for deployment from this validation",
    }
    Path(args.output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Deterministic Retention Validation Comparison",
        "",
        "The candidate completed 60 deterministic episodes and the unchanged baseline completed the same 60 fixed-seed episodes.",
        "",
        "| Condition | Start | Baseline balance (s) | Candidate balance (s) | Delta (s) | Candidate success | Candidate theta-limit |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for condition in ("unweighted_v20", "weighted_v11"):
        for mode in ("downward", "upright"):
            item = comparison[condition][mode]
            lines.append(
                f"| {condition} | {mode} | {item['baseline']['balance_mean_s']:.3f} | "
                f"{item['candidate']['balance_mean_s']:.3f} | {item['delta_balance_mean_s']:+.3f} | "
                f"{item['candidate']['success_rate_pct']:.0f}% | {item['candidate']['theta_limit_rate_pct']:.0f}% |"
            )
    lines += [
        "",
        "## Decision",
        "",
        "The candidate passed safety and swing-up retention: every episode captured upright and none reached the theta limit. It did **not** pass the strict overall qualification gate because unweighted upright mean balance was 6.786 s, below the predefined 8 s threshold.",
        "",
        "The weakness was partly present in the baseline (7.157 s), but adaptation reduced it by 0.371 s. Therefore, the checkpoint should remain simulation-only and should not replace either current hardware actor.",
    ]
    Path(args.output_md).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
