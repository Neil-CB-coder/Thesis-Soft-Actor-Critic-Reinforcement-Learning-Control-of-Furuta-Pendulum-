# V13 unweighted fitting review

## Decision

This folder is the current development candidate from the first fitting stage. It is suitable for a held-out validation run, but it is not yet a validated plant model.

## Data used

- Six release-aligned passive-decay trials: three Side A and three Side B.
- Eight matched powered calibration trials: two each at +80, -80, +100, and -100 PWM.
- Three delay-profile trials for dynamic comparison.
- The ±60 PWM records and all no-motion, weak, superseded, and outlier trials were excluded from moving-dynamics fitting. The exact accepted files, exclusions, reasons, and SHA-256 hashes are in `accepted_data_manifest.json`.

## Fitting sequence

1. Detect and remove the manual pre-release hold from every passive record.
2. Fit pendulum damping from the passive alpha trajectories.
3. Estimate direction-specific actuator dead zones from only the matched ±80/±100 repeat trials.
4. Jointly fit positive/negative torque gains, rotary-arm damping, stiffness, and friction against powered trajectories and passive theta reaction.
5. Compare zero-, one-, and two-sample post-telemetry delay candidates using three independent initial parameter sets each.

## Selected parameters

| Parameter | Value |
| --- | ---: |
| Positive torque gain | 0.1536465912 |
| Negative torque gain | 0.1972291760 |
| Theta damping | 0.0228533232 |
| Alpha damping | 0.0016277988 |
| Positive dead zone | 59.02695135 PWM |
| Negative dead zone | 65.36912752 PWM |
| Theta stiffness | 0.0014837237 |
| Theta friction loss | 0.0001556873 |
| Numerically selected delay | 2 samples at 100 Hz |

## Fit quality

| Dataset | Theta RMSE | Alpha RMSE |
| --- | ---: | ---: |
| Powered and delay trials, mean | 1.543 deg | 3.602 deg |
| Passive-decay trials, mean | 0.593 deg | 2.783 deg |

The delay-profile trials are the largest residuals: approximately 3.2–3.4 deg theta RMSE and 7.2–7.4 deg alpha RMSE. The two-sample delay candidate improves the joint objective by only 0.0933% relative to zero added delay, so the precise discrete delay is not strongly identifiable from this dataset.

## Visual and sensitivity review

Passive alpha decay is captured after release alignment. A small simulated theta coupling excursion remains during passive decay while hardware theta is nearly stationary. A targeted sensitivity check showed that increasing theta damping can suppress this excursion, but it increases the powered +100 PWM theta error from roughly 1–2 deg to more than 6 deg. This is a structural limitation of the present two-joint rigid-body plus static actuator map, not a reason to force an unphysical parameter value.

## Required next step

Do not refit after viewing the reserved validation result. Run the validation profile once using this frozen candidate, calculate the same theta/alpha RMSE and waveform checks, and then make a documented accept/reject decision.
