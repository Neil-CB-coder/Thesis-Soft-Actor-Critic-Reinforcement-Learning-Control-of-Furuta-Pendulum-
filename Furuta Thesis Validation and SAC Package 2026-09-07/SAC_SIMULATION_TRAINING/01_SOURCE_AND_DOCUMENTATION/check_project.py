"""Read-only structural checks; optionally compile models without running experiments."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
EXCLUDED_PARTS = {".venv", "__pycache__", "training_runs", "Final Files"}


def is_excluded(path):
    return bool(EXCLUDED_PARTS.intersection(path.relative_to(ROOT).parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-models", action="store_true", help="Also load non-protected XML models with MuJoCo")
    args = parser.parse_args()
    errors = []
    scripts = [p for p in ROOT.rglob("*.py") if not is_excluded(p)]
    for script in scripts:
        try:
            compile(script.read_text(encoding="utf-8-sig"), str(script), "exec", ast.PyCF_ONLY_AST)
        except (SyntaxError, UnicodeError) as exc:
            errors.append(f"{script.relative_to(ROOT)}: {exc}")
    models = [p for p in ROOT.rglob("*.xml") if not is_excluded(p)]
    for model in models:
        try:
            tree = ET.parse(model)
            compiler = tree.getroot().find("compiler")
            meshdir = compiler.get("meshdir", "") if compiler is not None else ""
            for mesh in tree.findall("./asset/mesh"):
                filename = mesh.get("file")
                if filename and not (model.parent / meshdir / filename).is_file():
                    errors.append(f"{model.relative_to(ROOT)}: missing mesh {meshdir}/{filename}")
        except (ET.ParseError, OSError) as exc:
            errors.append(f"{model.relative_to(ROOT)}: {exc}")
    for sketch in ROOT.rglob("*.ino"):
        if is_excluded(sketch):
            continue
        if not (sketch.parent / f"{sketch.parent.name}.ino").is_file():
            errors.append(f"Sketch folder has no matching main .ino file: {sketch.parent.relative_to(ROOT)}")
    required = [
        "furuta.xml", "furuta_env.py", "networks.py", "replay_buffer.py", "sac_agent.py",
        "training_utils.py", "train_sac.py", "evaluate_sac.py",
        "configs/sac_validated_v2.json", "configs/sac_smoke.json",
        "configs/sac_curriculum_v3.json",
        "configs/sac_curriculum_v3_smoke.json",
        "configs/sac_curriculum_safety_v4.json",
        "configs/sac_curriculum_safety_v4_smoke.json",
        "SAC_BASELINE_DIAGNOSIS_AND_V3_PLAN.md",
        "HYPERPARAMETERS_AND_PARAMETERS.md",
        "validation/alpha/furuta_validation_measured.xml",
        "validation/theta/furuta_theta_identification.xml",
        "validation/theta/furuta_validation_measured.xml",
        "validation/coupled/furuta_coupled_validation.xml",
        "models/furuta_validated_v2.xml",
        "models/furuta_validated_v2_actuator_map.json",
    ]
    for relative in required:
        if not (ROOT / relative).is_file():
            errors.append(f"Missing required file: {relative}")
    actuator_map_path = ROOT / "models/furuta_validated_v2_actuator_map.json"
    if actuator_map_path.is_file():
        try:
            actuator_map = json.loads(actuator_map_path.read_text(encoding="utf-8"))
            for key in ("positive_deadzone_pwm", "negative_deadzone_pwm"):
                value = float(actuator_map[key])
                if not 0.0 <= value < 255.0:
                    errors.append(f"{actuator_map_path.relative_to(ROOT)}: invalid {key}")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError, OSError) as exc:
            errors.append(f"{actuator_map_path.relative_to(ROOT)}: {exc}")
    # Read the launch map without importing or running any experiment scripts.
    launcher = ast.parse((ROOT / "run.py").read_text(encoding="utf-8"))
    workflows = next(ast.literal_eval(n.value) for n in launcher.body
                     if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "WORKFLOWS" for t in n.targets))
    for name, relative in workflows.items():
        if not (ROOT / relative).is_file():
            errors.append(f"Missing workflow {name}: {relative}")
    dependencies = ["numpy", "mujoco", "serial", "matplotlib", "gymnasium", "torch"]
    missing = [name for name in dependencies if importlib.util.find_spec(name) is None]
    print(f"Checked {len(scripts)} Python files, {len(models)} XML models, and {len(workflows)} workflow targets.")
    print("Final Files is excluded from checks and changes.")
    print("Missing packages in this interpreter: " + (", ".join(missing) if missing else "none"))
    if args.compile_models:
        if "mujoco" in missing:
            errors.append("MuJoCo is unavailable; model compilation was not performed.")
        else:
            import mujoco
            for model in models:
                try:
                    mujoco.MjModel.from_xml_path(str(model))
                except Exception as exc:
                    errors.append(f"MuJoCo compilation failed for {model.relative_to(ROOT)}: {exc}")
            print(f"Attempted MuJoCo compilation of {len(models)} models; no simulation or hardware was run.")
    for error in errors:
        print("ERROR: " + error)
    print("Structural checks: " + ("FAILED" if errors else "PASSED"))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
