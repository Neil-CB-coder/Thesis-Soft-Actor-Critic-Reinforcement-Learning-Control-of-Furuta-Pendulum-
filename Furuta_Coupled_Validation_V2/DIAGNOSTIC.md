# Direction-response diagnostic

This update investigates the repeatable final-theta shift that the current symmetric MuJoCo actuator model does not reproduce. It does not retune or replace the candidate model.

## Before any powered test

Upload `firmware/firmware.ino` from this package with motor power OFF. The collection program refuses to start a pulse unless firmware identifies itself as `COUPLED_V3` and reports theta zero 2832 and direction -1, matching `config.json`.

Keep motor power off while uploading. Close Arduino Serial Monitor before Python opens COM4. The collection program first performs a motor-off rest check. It refuses to continue unless theta is within 5 degrees of zero, alpha is within 10 degrees of downward, and motion during the check is small. Both joints must be free and untouched during collection.

## Required tests

Start every trial independently near theta zero with the pendulum down and settled. Do not run several commands without physically resetting and settling the rig between them.

```powershell
python coupled.py collect --profile positive
python coupled.py collect --profile negative
python coupled.py collect --profile reversed
```

Each command describes the selected profile, performs the rest check, and asks you to type `RUN` immediately before the powered test. The profiles are:

| Profile | 0.75–0.95 s | 2.00–2.20 s |
|---|---:|---:|
| positive | +100 PWM | 0 |
| negative | -100 PWM | 0 |
| reversed | -100 PWM | +100 PWM |

The command is normalized by dividing PWM by 255 in the processed CSV. All recordings last five seconds. Firmware turns the driver off at completion, encoder failure, or absolute theta of 30 degrees. Zero PWM places the existing DRV8871 control outputs low (coast). A software cutoff cannot prevent coast or overshoot, so keep the full arm path clear and be ready to turn off motor power.

Every trial receives a unique `data/<timestamp>_<profile>/` directory containing:

- `preflight_raw.csv`: motor-off rest data
- `raw.csv`: every received timestamp, raw count and PWM; flushed on every row
- `trial.csv`: calibrated angles, normalized input and derived velocities, only after a complete validated capture
- `metadata.json`: selected profile, firmware response, rest statistics, stop reason and completion status
- `diagnostics.json` and plots for theta, alpha, both velocities and input

An interrupted or rejected capture remains marked incomplete and does not receive a `trial.csv`. Never use its raw file as a completed experiment.

## Comparing completed tests

After all three commands complete, provide their exact trial paths to:

```powershell
python coupled.py diagnose data/<positive-folder>/trial.csv data/<negative-folder>/trial.csv data/<reversed-folder>/trial.csv
```

The command creates a timestamped `results/diagnostics_*` folder containing overlay plots and `diagnostics.json`. It reports pulse timing/input area, powered and coast theta changes, peak theta/alpha speeds, initial motion, final motion and net theta shift.

Compare positive versus negative single-pulse response and the reversed order. Direction-dependent response that repeats from comparable rest states would justify testing a richer actuator/friction model. These diagnostics must not be used as final validation if they influence model selection. Collect fresh inputs afterward for final validation.

## Velocities

The firmware preserves timestamped raw counts. Python unwraps positions, differentiates them and applies the same 15 Hz causal low-pass operation used for both hardware and simulated reporting. Velocity is saved for every completed diagnostic trial. Position remains the direct measurement; derived velocity quality depends on sampling and encoder quantization.
