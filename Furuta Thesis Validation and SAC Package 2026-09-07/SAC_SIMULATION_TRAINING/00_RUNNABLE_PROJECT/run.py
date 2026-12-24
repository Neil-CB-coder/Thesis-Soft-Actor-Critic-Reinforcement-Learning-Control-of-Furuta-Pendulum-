"""Launch a named workflow using this Python interpreter and a stable directory."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
WORKFLOWS = {
    "check": "check_project.py",
    "sac-check": "collect_test.py",
    "sac-train": "train_sac.py",
    "sac-evaluate": "evaluate_sac.py",
    "alpha": "validation/alpha/validation_runner_alpha_only.py",
    "alpha-refine": "validation/alpha/validation_runner_alpha_refine.py",
    "direction-view": "validation/alpha/furuta_theta_direction_visualization.py",
    "theta": "validation/theta/validation_runner_theta_auto.py",
    "coupled": "validation/coupled/validation_runner_coupled_auto.py",
    "ready": "validation_runner_ready.py",
    "damping": "validation_runner_with_damping.py",
}


def main():
    parser = argparse.ArgumentParser(
        description="Furuta workflows. 'check' inspects files without operating hardware.",
        epilog="Other workflows retain their original experiment settings. "
               "For ready, pass --xml with a path relative to this project or an absolute path.",
    )
    parser.add_argument("workflow", nargs="?", choices=WORKFLOWS)
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="Arguments for the selected script")
    args = parser.parse_args()
    if args.workflow is None:
        parser.print_help()
        return 0
    arguments = args.arguments
    if arguments[:1] == ["--"]:
        arguments = arguments[1:]
    script = ROOT / WORKFLOWS[args.workflow]
    return subprocess.call([sys.executable, str(script), *arguments], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
