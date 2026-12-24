# Weighted Retention Hardware Evaluation

Date: 2026-11-23  
Condition: 50 g payload at approximately 250 mm from the pendulum hinge  
Groups: 10 original V11 weighted trials and 10 retention-model weighted trials

## Result

The retention actor preserved weighted swing-up: both groups achieved 10/10
swing-ups. Mean swing-up time was effectively unchanged (0.921 s for retention
versus 0.924 s for original V11), and mean cumulative balance time was nearly
preserved (7.53 s versus 7.60 s).

The retention actor did not improve stabilization quality. Final-sample
stabilization was 8/10 for retention versus 9/10 for original V11. Upright theta
bias remained large (77.26 deg versus 76.43 deg), centered-stable time remained
near zero, and the upright PWM-delta RMS point estimate increased (85.64 versus
78.89). With only 10 independent trials per group, the uncertainty intervals for
these performance differences are wide, so small differences must not be claimed
as proven improvements.

Safety-related excursion improved in this batch. The retention trials had no
theta-guard samples, while the original V11 batch averaged 14.4 guard samples per
trial. Mean maximum absolute theta decreased from 128.66 deg to 120.13 deg. All
20 runs were firmware-fault-free and ended by duration completion.

## Thesis interpretation

This is useful evidence that replay-based retention preserved weighted swing-up
and most weighted balance behavior. It is not evidence that the retention actor
is a better final weighted controller. For the disturbance experiment, use the
original approved policies:

- V20 upright-excitation actor in ordinary deterministic policy mode, without
  its identification excitation, for the unweighted condition.
- Original V11 delay-aware actor for the 50 g, 250 mm weighted condition.

The retention actor is excluded from disturbance testing.

## Metric definitions

- Swing-up: first sample with absolute alpha at or below 10 deg.
- Balanced sample: absolute alpha at or below 10 deg and absolute alpha-dot at
  or below 20 deg/s.
- Stabilization success: the final sample is balanced. Stabilization time is the
  start of the final uninterrupted balanced segment.
- Centered-stable sample: balanced, absolute theta at or below 30 deg, and
  absolute theta-dot at or below 45 deg/s.
- Difference intervals: nonparametric bootstrap, 10,000 resamples, fixed seed
  20261123.
