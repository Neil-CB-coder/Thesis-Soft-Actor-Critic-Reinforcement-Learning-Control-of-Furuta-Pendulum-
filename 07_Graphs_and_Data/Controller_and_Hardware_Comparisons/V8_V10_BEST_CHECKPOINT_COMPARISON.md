# V8 vs V10 best-checkpoint comparison

V8 uses checkpoint 260,000 and V10 uses checkpoint 240,000. Each saved evaluation contains 10 deterministic episodes of 10 seconds.

## Common centered-stability definition

Both raw traces were recalculated using: |alpha error| <= 10 degrees, |alpha dot| <= 20 deg/s, |theta| <= 15 degrees, and |theta dot| <= 30 deg/s.

| Mode | Policy | Success | Swing-up (s) | Pendulum-only balance (s) | Centered balance (s) | Final centered stability | Post-swing centered occupancy | Mean abs(theta) while pendulum-stable | Max abs(theta) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Downward | V8 | 100.0% | 2.417 | 7.498 | 0.0 | 0.0% | 0.0% | 32.984 deg | 87.668 deg |
| Downward | V10 | 100.0% | 2.38 | 7.5 | 5.642 | 100.0% | 73.9% | 8.918 deg | 88.911 deg |
| Upright | V8 | 100.0% | 0.021 | 9.889 | 0.184 | 0.0% | 1.8% | 33.043 deg | 37.847 deg |
| Upright | V10 | 100.0% | 0.015 | 9.859 | 7.146 | 90.0% | 71.5% | 9.146 deg | 31.383 deg |
| Middle | V8 | 100.0% | 1.178 | 8.674 | 0.0 | 0.0% | 0.0% | 35.811 deg | 98.571 deg |
| Middle | V10 | 100.0% | 0.859 | 8.753 | 5.984 | 80.0% | 65.5% | 10.626 deg | 86.519 deg |

## Interpretation limits

The saved V8 headline balance and stabilization metrics used only pendulum angle and pendulum angular velocity. V10 added arm position and arm velocity to the stability definition. The common reanalysis above is therefore the valid direct comparison.

Cumulative reward is omitted because V10 changed the reward function. The two saved evaluation sets also use different checkpoint-derived random seeds, so this is a distribution-level comparison rather than a paired-seed experiment.

## Result

V10 preserves V8's pendulum-only balance performance while correcting the arm-position drift that V8's original stability metric ignored. V10 is the stronger checkpoint for the thesis objective that requires stabilization within the defined theta region.
