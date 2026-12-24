# FurutaSimulation

Simulation, hardware identification, and coupled validation for the Furuta pendulum.

## Folder map

```text
FurutaSimulation/
  run.py                         workflow launcher
  check_project.py               read-only structure/model checks
  furuta_env.py                  MuJoCo/Gymnasium environment
  networks.py                    actor and critic networks
  replay_buffer.py               experience buffer
  sac_agent.py                   SAC components
  collect_test.py                integration check, not a full training pipeline
  furuta.xml + meshes/           original core simulation model and its assets
  models/                        explicitly selected validated models and maps
  validation_runner_ready.py     general validator; explicit --xml required
  validation_runner_with_damping.py
  validation_results/            general validator outputs
    with_damping/                older damping runner outputs, created when run
  validation/
    alpha/                       collection, refinement, viewer, model and results
    theta/                       identification, firmware, models and results
    coupled/                     coupled validation, firmware, model and results
  hardware_tools/                calibration and motor direction sketches
  archives/                     existing compressed result snapshot
  Final Files/                  user-managed folder, left exactly unchanged
```

Each validation directory is a complete workflow bundle. Keep its XML, meshes, firmware and working results together. The original nested theta/coupled wrapper folders were removed. Core modules remain together to preserve their local imports.

## Python environment

Use the Python environment that you use for the existing simulation. The launcher uses that same interpreter for its child workflow. For a new environment:

```powershell
python -m pip install -r requirements.txt
```

For validation only, use `requirements-validation.txt`. These files list imported packages; they are not version-locked reproduction environments. Record the versions from your working installation when archiving a reproducible run.

## Start here

From this directory:

```powershell
python run.py
python run.py check
python run.py check --compile-models
```

`check` parses Python and XML, verifies mesh paths, sketch folder names and workflow targets, and reports missing packages. It does not import experiment scripts or operate hardware. `--compile-models` additionally loads the models with MuJoCo without stepping simulations. `Final Files` is excluded. Missing packages are informational for structural checks; requesting model compilation without MuJoCo fails explicitly.

The launcher also works when invoked using its absolute path from another directory. XML arguments supplied to `ready` are relative to this project directory unless absolute.

## Workflows

| Command | Purpose | Existing behavior |
| --- | --- | --- |
| `python run.py sac-check` | Exercise SAC using the original model | Simulation only |
| `python run.py sac-check --validated` | Exercise SAC using the frozen V2 model and PWM map | Simulation only |
| `python run.py alpha` | Alpha free-decay collection and identification | Physical experiment |
| `python run.py alpha-refine` | Refine damping using existing alpha hardware CSV | Reuses saved data; rewrites derived outputs |
| `python run.py direction-view` | Visualize theta direction | MuJoCo viewer |
| `python run.py theta` | Theta damping and torque identification | Physical experiment by default |
| `python run.py coupled` | Three coupled validation trials | Physical experiments by default |
| `python run.py ready --xml <model.xml>` | General validator using an explicitly chosen model | Physical experiment |
| `python run.py damping` | Original damping-sweep pipeline | Physical experiment |

The `ready` runner's formerly expected XML is absent from the root. It now requires `--xml` so the operator chooses the model appropriate to the experiment. No replacement model was silently selected or copied out of `Final Files`. Its existing preflight requires the chosen XML to have a neighboring `meshes` directory. Existing mode, torque-calibration guards and control settings remain unchanged.

## Validated coupled model

Select the independently validated V2 model explicitly in Python:

```python
from furuta_env import FurutaEnv

env = FurutaEnv.validated()
```

or run the simulation-only SAC integration check:

```powershell
python run.py sac-check --validated
```

The policy action represents normalized hardware PWM in `[-1, 1]`. `FurutaEnv`
applies the measured positive and negative PWM dead zones before driving the
XML's two directional actuators. Keep `models/furuta_validated_v2.xml` and
`models/furuta_validated_v2_actuator_map.json` together. The environment rejects
the multi-actuator XML when its companion map is omitted.

The default `FurutaEnv()` continues to load the original `furuta.xml`. The frozen
model artifacts passed two independent coupled-validation trials archived under
`THESIS/Experiment Archive/Coupled Validation 2026-09-06`.

Direct execution of the original script filenames is still supported at their new locations. The default `FurutaEnv()` model is anchored to `furuta_env.py`, while explicitly supplied relative XML paths retain their normal working-directory interpretation.

## Hardware and data

Read the theta and coupled README files before their experiments. Review each runner's serial port and the sketch calibration values. Existing confirmation prompts, limits, pulse sequences, and numerical settings were preserved. Theta and coupled still default to `REUSE_HARDWARE_DATA = False`; set that existing option to True when intentionally reprocessing a recording.

The alpha refinement runner expects `validation/alpha/validation_results/hardware_data.csv`. Theta and coupled retain their own original result-folder names. Working output filenames can be overwritten by another run, so archive complete snapshots under `THESIS/Experiment Archive` before repeating a run. Do not use filenames alone to deduplicate mesh assets: the root arm/pendulum meshes differ from the validation versions.

The older damping runner now writes consistently to `validation_results/with_damping/` instead of the caller's directory. The general `ready` runner retains `validation_results/`. Those output paths are created only when their main workflows execute.

Theta's generated candidate XML now refers to `../meshes` from its results directory, and the existing working candidate was updated only in that path attribute. Copy the candidate together with its assets, or update its asset reference if exporting it elsewhere. Historical snapshots outside this project were not modified.

## Change boundaries

The cleanup changes organization, launch/path handling, documentation and structural checks. Physics parameters, SAC calculations, firmware, input CSVs, plots and STL contents are preserved. Importing `collect_test.py` no longer runs its integration experiment; executing it still runs the same calculations. `Final Files` was not moved, renamed or edited, and any pre-existing issues inside it remain outside this cleanup.
