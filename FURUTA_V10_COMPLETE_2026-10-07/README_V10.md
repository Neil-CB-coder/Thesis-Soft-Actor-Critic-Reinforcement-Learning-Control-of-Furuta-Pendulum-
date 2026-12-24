# Furuta V10 complete package

V10 is the selected 240,000-step policy from the completed 270,000-step
single-SAC recalibration run. It uses the V8 simulation dynamics, a five-state
observation, centered stabilization rewards, and a simulated theta envelope of
+/-170 degrees. The policy remains one SAC actor for swing-up and stabilization;
there is no runtime hybrid controller.

## Why step 240,000 was selected

The deterministic 10-episode evaluations at step 240,000 gave:

| Initial condition | Swing-up success | Mean swing-up time | Mean balance time | Mean stabilization time |
|---|---:|---:|---:|---:|
| Downward | 100% | 2.380 s | 5.642 s | 8.966 s |
| Upright diagnostic | 100% | 0.015 s | 7.146 s | 9.190 s |
| Middle diagnostic | 100% | 0.859 s | 5.984 s | 9.403 s |

No theta-guard interventions or theta-limit terminations occurred in those
evaluations. Training continued to 270,000 steps, but the final policy regressed
to 0.764 seconds of mean downward-start balance time and did not satisfy the
stabilization metric. V10 therefore identifies step 240,000 as the deployment
candidate while retaining the full run for audit and comparison.

## Package contents

- `hardware_deployment/raspberry_pi_5_v10`: NumPy actor, controller, and staged
  Raspberry Pi commissioning configurations.
- `hardware_deployment/nano_firmware_unchanged`: the unchanged Nano firmware.
- `training_config`: the exact configuration used and the selected PyTorch
  checkpoint.
- `training_source`: source files and dependency lock used by the training run.
- `training_archive/v10_centered_170deg_270k_full`: all checkpoints, evaluation
  traces, summaries, histories, and plots from the full run.
- `selected_evaluations`: concise copies of the three step-240,000 summaries.
- `visualization`: verified MuJoCo animation, contact sheet, visual model, and
  reusable viewer/rendering scripts for V10.
- `SHA256SUMS.txt`: hashes for package integrity checks.

The +/-170-degree value is a simulation training envelope. It does not replace
the hardware safety limits. The staged host limits remain 80 degrees and 100
degrees, while the Nano firmware retains its independent 110-degree fault limit,
watchdog, encoder checks, and command validation.

## Raspberry Pi deployment

From Windows CMD:

```cmd
scp -r "%USERPROFILE%\Desktop\FURUTA_V10_COMPLETE_2026-10-07\hardware_deployment\raspberry_pi_5_v10" neil@furuta-pi.local:/home/neil/
```

On the Raspberry Pi:

```bash
cd ~/raspberry_pi_5_v10
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-rpi5.txt
.venv/bin/python rpi5_controller_v10.py --mode self-test
```

The self-test must report checkpoint step 240000 and PASS before any powered
commissioning run.

## MuJoCo visualization

Open `visualization/v10_mujoco_demo.webp` for the rendered 10-second V10
swing-up and centered-balance replay. The replay uses seed 203849133, which is
episode 1 of the saved step-240,000 downward evaluation. Its recorded result is
2.41 seconds to swing up, 5.10 seconds of centered balance, and no theta-limit
event.

