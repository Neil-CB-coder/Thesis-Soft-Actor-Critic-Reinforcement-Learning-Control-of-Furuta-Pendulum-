# Furuta Thesis Validation and SAC Package

Created: 2026-09-07 19:48:24 +08:00

This package collects the files that were used, generated, or found useful in
the completed physical-model validation phase and the current simulation-only SAC
simulation-training phase. The package is a copy: the working project and the
active training process remain in their original locations.

## VALIDATION_PHASE

### 01_ALPHA_DAMPING_ARCHIVE

Hardware alpha free-decay recordings, processing outputs, plots, scripts, model
assets, and the selected pendulum-joint damping evidence.

### 02_THETA_DAMPING_ARCHIVE

Theta motor/arm identification recordings, parameter sweeps, aligned simulation
data, plots, firmware, and candidate models used to identify the arm dynamics.

### 03_COUPLED_VALIDATION_COMPLETE_ARCHIVE

The authoritative end-to-end validation archive. It includes excitation data,
dead-zone and asymmetric actuator fits, delay and friction investigations,
firmware, candidate/frozen models, verification notes, and both final V2
replication trials. The final V2 model passed two independent frozen trials.

Reported trial measures:

| Trial | Theta | Alpha | Theta velocity | Alpha velocity | Final shift error |
| --- | ---: | ---: | ---: | ---: | ---: |
| First frozen V2 trial | 1.5539 deg | 0.9527 deg | 4.7328 deg/s | 7.8058 deg/s | 1.1406 deg |
| Independent retest | 0.8398 deg | 0.9022 deg | 4.3969 deg/s | 7.8983 deg/s | 0.3008 deg |

### 04_ORGANIZED_VALIDATION_WORKFLOWS

The cleaned project copies of the alpha, theta, and coupled validation runners,
their data/results, Arduino sketches, and the general validation utilities.

### 05_VALIDATED_V2_MODEL

The frozen MuJoCo XML, its asymmetric PWM dead-zone map, and all three STL mesh
assets. Keep models and meshes together because the XML uses their relative
directory relationship.

### 06_METHODOLOGY_REFERENCE

The signed proposal used to confirm the +/-155-degree arm envelope, SAC state,
reward structure, and ten-trial evaluation definitions.

## SAC_SIMULATION_TRAINING

### 00_RUNNABLE_PROJECT

A clean SAC project with the original working directory layout preserved. After
creating its virtual environment from requirements-lock.txt, commands in its
README can be run directly. Completed run records are stored separately below.

### 01_SOURCE_AND_DOCUMENTATION

The complete runnable SAC implementation: environment, actor/critics, replay
buffer, update logic, training/evaluation entry points, project checks, launcher,
construction notes, README, original comparison XML, and dependency records.

### 02_CONFIGURATIONS

sac_validated_v2.json is the 500,000-step experiment configuration.
sac_smoke.json is the short construction check. Both record the reward weights,
episode duration, +/-155-degree arm limit, terminal penalty, seeds, replay-buffer
settings, learning rates, evaluation schedule, and checkpoint schedule.

### 03_ENVIRONMENT

VS Code interpreter settings. Recreate the project virtual environment from
requirements-lock.txt in
the source/documentation folder; the large machine-specific virtual environment
is intentionally omitted.

### 04_VALIDATED_MODEL_AND_ASSETS

The same frozen V2 model and meshes used by the SAC environment, included here
so this phase remains understandable on its own.

### 05_VERIFIED_SMOKE_TEST

A completed 1,200-step end-to-end run proving collection, SAC gradients,
evaluation, CSV/JSON output, plotting, and checkpoint writing. Zero swing-up in
this deliberately short run is expected and is not a controller result.

### 06_VERIFIED_RESUME_TEST

A run resumed from the 600-step smoke checkpoint, proving that model,
optimizers, entropy temperature, replay buffer, counters, and random states load
and continue correctly.

### 07_FULL_TRAINING_SNAPSHOT

The completed 500,000-step CPU baseline, including its final resumable checkpoint, run logs, evaluation history, final trajectories, and training plot. The final ten deterministic trials achieved 0% swing-up, 0 seconds balance time, and 0% theta-limit activation. Read COMPLETED_RUN_STATUS.md before using the checkpoint.

### 08_VERIFIED_V3_SMOKE_TEST

A completed 1,500-step construction run for the V3 curriculum. It verified all
three initialization stages, SAC updates, downward-only evaluation, checkpoints,
CSV/JSON output, and plotting. Its short-run performance is a pipeline check and
is not a control result.

### 09_STOPPED_V3_RUN`r`n`r`nV3 was stopped at its 300,000-step checkpoint after all ten 275,000-step downward-start evaluation trials hit the hard theta limit. Its logs, checkpoint, and trajectories document the early-termination reward shortcut.`r`n`r`n### 10_VERIFIED_V4_SMOKE_TEST`r`n`r`nA completed end-to-end smoke run verifying the corrected 750 terminal penalty, +/-130-degree soft guard, new safety metrics, curriculum, SAC updates, checkpoints, and plots.`r`n`r`n### 11_V4_PAUSED_RUN`r`n`r`nV4 is paused at its complete 25,000-step checkpoint. This folder contains the resumable checkpoint, early evaluation, logs, and exact resume command. V4 retains one policy and the V3 curriculum while closing the safety-termination loophole.`r`n
## Research-objective alignment

- One policy for swing-up and stabilization: implemented structurally. A single SAC actor observes theta, alpha, theta velocity, and alpha velocity and produces the motor action throughout every episode. There is no handoff to a second stabilizing policy and no mode switch.
- Simulation safety measure: implemented in a limited, measurable form. The environment bounds the action, enforces the validated +/-155-degree theta envelope, applies a -150 terminal penalty, ends the episode on a limit violation, and records the safety-activation rate.
- Hardware safety supervisor: still pending. Before transferring a policy to the real pendulum, add commissioned velocity limits, guard-band command clipping near the arm limits, a communication timeout that commands zero torque, and microcontroller-side enforcement and event logging.
- Control performance: not established yet. The completed 500,000-step baseline recorded zero successful swing-ups. V3 was stopped after learning to hit the theta limit in all ten evaluated trials. V4 is the active corrected experiment; no policy is successful until downward-start evaluation demonstrates swing-up, balance, and acceptable guard/limit rates.

## Parameter register

`SAC_SIMULATION_TRAINING/00_RUNNABLE_PROJECT/HYPERPARAMETERS_AND_PARAMETERS.md` is the consolidated reference for every important physical-model parameter, encoder convention, environment and safety setting, reward coefficient, SAC hyperparameter, and full-training setting. Each entry includes its value, unit where applicable, and selection rationale.

## Exclusions

- .venv and Matplotlib caches: machine-specific and reproducible from the lock file.
- __pycache__, .pyc, and temporary vendored serial-package caches: disposable.
- Final Files: deliberately unchanged and not used as the selected V2 model.
- Early duplicate smoke runs: replaced by the verified smoke and resume records.

FILE_INVENTORY.csv lists every copied file with its phase, relative path, size,
and SHA-256 hash.









