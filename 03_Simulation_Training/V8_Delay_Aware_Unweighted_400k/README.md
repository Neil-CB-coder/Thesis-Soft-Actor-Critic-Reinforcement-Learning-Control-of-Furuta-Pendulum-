# V8 Delay-Aware Unweighted Simulation Experiment

## Scope

This branch tests the original no-payload V8 SAC task with an explicit two-step
command delay and two pending normalized commands appended to the observation.
The plant is `hardware_supported_v3` with no added payload. The actor remains a
single SAC policy for swing-up and stabilization.

The validated original V8 checkpoint and Raspberry Pi package were not modified.
This experiment is simulation-only and is not approved for hardware deployment.

## Controlled change from V8

- Original V8 reward, curriculum, SAC hyperparameters, replay capacity, and
  safety envelope were retained.
- Nominal command delay: two control steps (20 ms at 100 Hz).
- Observation dimension: seven rather than five, with two pending commands.
- Training completed at 400,000 simulation steps after resuming the full 270,000-
  step checkpoint and replay buffer.

## Selected result

The 400,000-step checkpoint is selected by the current primary simulation
metrics. Its independent 10-episode downward-start evaluation reported:

- swing-up success: 100% (10/10)
- mean swing-up time: 2.523 s
- mean accumulated balance time: 7.129 s
- mean stabilization timestamp: 9.595 s
- theta-guard episode rate: 0%
- theta-limit termination rate: 0%
- mean maximum absolute theta: 112.136 deg
- mean absolute requested action: 0.4319

The scheduled 400,000-step evaluation gave nearly identical results: 100%
swing-up, 2.536 s mean swing-up time, 7.143 s mean balance time, and no guard or
theta-limit activations.

## Interpretation and remaining gate

The late training trajectory was non-monotonic, so the selected numbered
checkpoint is retained explicitly rather than assuming that every later update
would improve performance. Before hardware commissioning, evaluate this actor
against original V8 under matched seeds and the same delay model, including RMS
theta, RMS upright error, RMS PWM, command-to-command PWM change, and PWM sign
reversals. A separate staged Raspberry Pi package and safety review are required.

## Archived contents

- `Checkpoint/step_000400000.pt`: selected full checkpoint and replay state
- `Configs/`: original and resume experiment configurations
- `Code/`: training, environment, SAC, replay, and validation sources
- `Model/`: no-payload MuJoCo XML and measured actuator map
- `Results/`: histories, final summary, training graph, and complete selected
  scheduled/final evaluation traces for downward, upright, and middle starts
