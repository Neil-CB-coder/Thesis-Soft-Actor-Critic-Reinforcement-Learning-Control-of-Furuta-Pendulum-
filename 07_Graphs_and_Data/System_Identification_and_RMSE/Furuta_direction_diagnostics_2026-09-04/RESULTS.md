# Furuta direction-response diagnostic results

Date: 2026-09-04

All three new trials passed the firmware, configuration, rest, timing, direction, sample-count, and completion checks. The firmware reported `COUPLED_V3,2832,-1`. Both joints were stationary before every run, theta began within 1.76 degrees of zero, and alpha began within 0.71 degrees of downward (180 degrees).

## Single-pulse comparison

| Measurement | +100 PWM | -100 PWM |
|---|---:|---:|
| Net theta shift | +16.875 deg | -17.578 deg |
| Powered theta change | +9.932 deg | -9.492 deg |
| Coast theta change | +6.943 deg | -8.086 deg |
| Peak theta speed | 83.290 deg/s | 86.691 deg/s |
| Peak alpha speed | 102.914 deg/s | 104.241 deg/s |
| Final theta speed | approximately 0 deg/s | approximately 0 deg/s |

The motor and mechanism respond similarly in the two directions. The net-movement magnitudes differ by 0.703 degrees (about 4.1% of their mean), while peak-theta-speed magnitudes differ by about 4.0%. These data do not support adding a large direction-dependent motor gain.

## Pulse-order comparison

The new reversed test applied -100 PWM first and +100 PWM second. It ended with a +3.753 degree theta shift. The three earlier forward-order trials applied +100 first and -100 second; they ended between -3.96 and -4.31 degrees.

| Sequence | First pulse: powered + coast | Second pulse: powered + coast | Final shift |
|---|---:|---:|---:|
| Forward trial 1: + then - | +17.23 deg | -21.18 deg | -3.96 deg |
| Forward trial 2: + then - | +17.31 deg | -21.53 deg | -4.22 deg |
| Forward trial 3: + then - | +17.84 deg | -22.15 deg | -4.31 deg |
| Reversed: - then + | -18.72 deg | +22.41 deg | +3.75 deg |

Reversing pulse order reverses the residual displacement. In either order, the second pulse produces roughly 22 degrees of total theta movement, while the first produces roughly 17 to 19 degrees. The mismatch therefore follows pulse order and system state, rather than a fixed positive/negative actuator bias. The pendulum was moving after the first pulse, so its coupled state is a likely contributor; friction, stiction, backlash, and motor speed dependence can also contribute.

## Modeling decision

Keep a symmetric actuator gain for the next iteration. Do not lock alpha or try to eliminate all pendulum swing during coupled validation. Standardize the initial condition at theta near zero, alpha downward, and both velocities near zero, then allow alpha to swing freely. The model should reproduce the state-dependent response to the second pulse.

The next model-development step is to test a symmetric nonlinear loss model, beginning with Coulomb plus viscous theta friction and, if needed, motor back-EMF/speed dependence. Fit this only on designated identification trials. After selecting the model, collect a new pulse timing or amplitude that was not used during model selection for final validation.

## Included records

- `positive`, `negative`, and `reversed`: raw encoder/PWM streams, processed trial CSV files, metadata, diagnostic JSON, and five plots per run.
- `new_combined_plots`: overlays of the three new trials.
- `legacy_forward_comparison`: metrics and overlays for the three earlier forward-order trials.

Velocities are derived from timestamped encoder positions using the existing 15 Hz causal low-pass operation. Position is the direct measurement; velocity estimates depend on encoder resolution and sampling.
