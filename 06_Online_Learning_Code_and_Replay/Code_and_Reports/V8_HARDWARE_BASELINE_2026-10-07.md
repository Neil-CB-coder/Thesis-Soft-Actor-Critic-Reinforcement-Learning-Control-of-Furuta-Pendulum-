# V8 hardware baseline — 2026-10-07

## Source

Ten deterministic V8 step-260000 hardware trials from:

`C:\Users\Neil Christian\Desktop\Furuta V8 Complete Package 2026-09-13\HARDWARE_DEPLOYMENT\hardware_logs\Baseline Tests`

The requested episode duration was 10 seconds. The software theta boundary was
100 degrees and the independent Nano boundary was 110 degrees. Termination is
inferred from the traces because companion JSON metadata was not copied into the
baseline folder.

## Metric definitions

- Swing-up entry: first sample with absolute alpha error at or below 10 degrees.
- Stable sample: absolute alpha error at or below 10 degrees and absolute alpha
  velocity at or below 20 degrees per second.
- Stabilization: an uninterrupted stable interval that remains active at the end
  of the episode, matching the V8 simulation evaluator.
- Centered stable sample: stable sample with absolute theta at or below 15
  degrees and absolute theta velocity at or below 30 degrees per second.
- Theta-limit termination: an early-ending trace whose maximum absolute theta
  reached at least 99 degrees.

## Aggregate result

| Metric | Result |
|---|---:|
| Trials | 10 |
| Swing-up angle-entry success | 10/10 (100%) |
| Swing-up time | 0.796 ± 0.021 s |
| Total time within ±10° of upright | 0.957 ± 0.397 s |
| Longest continuous interval within ±10° | 0.273 ± 0.138 s (maximum 0.521 s) |
| Longest continuous interval within ±15° | 0.862 ± 0.395 s (maximum 1.755 s) |
| Stabilized at episode end | 0/10 (0%) |
| Stabilization time | Not achieved |
| Mean pendulum-only balance time | 0.056 ± 0.028 s |
| Mean centered balance time | 0.000 s |
| Inferred theta-limit terminations | 10/10 (100%) |
| Completed 10-second episodes | 0/10 (0%) |
| Mean episode duration | 2.178 ± 0.592 s |
| Mean final theta | +109.011 ± 0.418 deg |
| Largest absolute theta | 109.775 deg |
| Mean absolute PWM | 199.84 |
| Mean fraction near PWM saturation (absolute PWM >= 250) | 49.88% |
| Mean maximum absolute theta velocity | 446.67 deg/s |
| Mean maximum absolute alpha velocity | 1144.55 deg/s |

## Trial results

| Log | Duration (s) | Swing-up (s) | Stable time (s) | Final theta (deg) | Inferred termination |
|---|---:|---:|---:|---:|---|
| 153601 | 2.541 | 0.825 | 0.090 | 108.721 | theta limit |
| 153652 | 2.046 | 0.782 | 0.120 | 109.160 | theta limit |
| 153725 | 1.359 | 0.767 | 0.050 | 108.105 | theta limit |
| 153759 | 3.626 | 0.838 | 0.050 | 109.072 | theta limit |
| 153838 | 1.978 | 0.815 | 0.060 | 109.072 | theta limit |
| 153911 | 1.748 | 0.785 | 0.060 | 108.809 | theta limit |
| 153943 | 2.061 | 0.788 | 0.030 | 109.424 | theta limit |
| 154034 | 1.694 | 0.791 | 0.020 | 109.775 | theta limit |
| 154113 | 2.522 | 0.777 | 0.040 | 108.896 | theta limit |
| 154203 | 2.205 | 0.791 | 0.040 | 109.072 | theta limit |

## Interpretation

V8 reliably supplies enough energy to pass through upright. The visual report
that it balanced briefly is supported by the angle data: on average the pendulum
spent 0.957 seconds inside the ±10-degree upright band, with a longest continuous
interval of 0.521 seconds in the best trial. At a ±15-degree visual tolerance,
the best continuous interval was 1.755 seconds.

These angle-only intervals do not meet the stricter stabilization definition.
When the alpha-velocity limit of 20 degrees per second is also applied, the mean
total stable time is 0.056 seconds and the mean longest uninterrupted interval is
only 0.013 seconds. The arm continues toward positive theta and every run ends at
the travel boundary. The repeatable failure provides a useful pre-adaptation
baseline and approximately 2,166 measured transitions for the first
online-learning batch. Terminal transitions must retain the theta-limit penalty
when imported into the replay buffer.
