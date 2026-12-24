# Furuta pulse-delay sweep

This package tests whether the unequal first/second pulse response changes with the pendulum state. It does not recalibrate the encoders, retune the model, or serve as final validation.

The local `serial` directory is the official pyserial 3.5 package (BSD-3-Clause), included because Windows denied access to two pip-created serial-package directories during preparation. Python loads this local copy first, avoiding the unresolved/empty `serial` namespace that prevented COM4 from opening. See `PYSERIAL_NOTICE.md`.

## Fixed configuration

- theta zero count: 2832; positive direction: counterclockwise from above (`theta_direction = -1`)
- alpha zero: upright; downward is 180 degrees; clockwise from the agreed front view is positive
- first pulse: +100 PWM from 0.75 to 0.95 s
- second pulse: -100 PWM for 0.20 s
- total recording: 6.00 s at approximately 100 Hz
- firmware theta cutoff: 30 degrees

Only second-pulse timing changes:

| Profile | Second pulse |
|---|---:|
| `short` | 1.50–1.70 s |
| `reference` | 2.00–2.20 s |
| `long` | 2.50–2.70 s |

## Before collection

With motor power off, upload `firmware/firmware.ino`. It identifies as `DELAY_V1`; the Python program refuses to start a pulse against a different firmware version or theta configuration. Close Arduino Serial Monitor after uploading.

Before every run, switch motor power off, return theta near zero, let alpha settle downward, and leave both joints free. Switch motor power on only after the mechanism is reset and the arm path is clear. The Python preflight refuses the run if theta, alpha, or their rest motion is outside the existing limits.

Run one command at a time:

```powershell
python delay_sweep.py collect --profile short
python delay_sweep.py collect --profile reference
python delay_sweep.py collect --profile long
```

Type `RUN` only when prompted. Reset and settle the mechanism independently between commands. A completed run stores raw timestamps/counts/PWM, calibrated angles, derived velocities, metadata, plots, and diagnostics under a unique `data` folder. Incomplete runs remain marked incomplete and do not receive a processed trial CSV.

After all three complete, pass their exact `trial.csv` paths to:

```powershell
python delay_sweep.py diagnose data/<short>/trial.csv data/<reference>/trial.csv data/<long>/trial.csv
```

The diagnostic JSON records theta and alpha plus a five-sample backward slope for both velocities immediately before the second pulse. It also reports theta shift over the common window 2.5–3.0 seconds after each second pulse, so every delay receives the same post-pulse observation interval.

## Interpretation boundary

If residual displacement changes with the pre-second-pulse alpha state, coupled state dependence is supported. A constant residual across substantially different alpha states would instead motivate a motor/driver startup investigation. This sweep cannot uniquely identify inertia, friction, or electrical parameters and must remain model-development data. Collect a fresh input after the model is frozen for final validation.

## Asymmetric-drive candidate

The September 6 delay sweep showed that equal positive and negative PWM pulses do not produce equal arm motion. `model_asymmetric.xml` keeps the coupled pendulum dynamics and represents this repeatable drive imbalance with separate one-sided positive and negative actuators. `asymmetric_fit.py` estimates both effective gains and theta viscous damping while keeping the measured alpha damping fixed.

Fit two identification trials and preserve a third as a holdout:

```powershell
python asymmetric_fit.py fit <short-trial.csv> <reference-trial.csv>
python asymmetric_fit.py validate <parameters.json> <long-trial.csv>
```

The original `model.xml` remains the symmetric baseline. Candidate XML files are written under `results/asymmetric_fit_*`; they do not replace the baseline automatically.

## Post-validation actuator development

The first frozen reversed-order validation failed. The subsequent `actuator_sweep` identified direction-dependent PWM breakaway thresholds. `deadzone_fit.py` records the intermediate dead-zone-only model. `spring_friction_fit.py` combines the measured dead zones with theta stiffness and Coulomb friction; its accepted development result is under `results/spring_friction_fit_20260906_210610_908487`.

The spring-friction XML must be used with its `actuator_map.json` command transformation. The development data include the failed validation trial, so a new unseen trajectory is required for final validation.
