# Furuta encoder monitor — 2026-09-04

Motor power was off. The Nano was available on COM4 and streamed both AS5600 raw counts. The new firmware's `STREAM` command was used; no powered motor trial was run.

Configured references:

- Theta zero count: 2832; direction: -1
- Alpha upright count: 876; raw clockwise direction: +1
- Derived alpha downward count: 2924

Observed positions:

| Condition | Displayed angle | Typical raw count |
|---|---:|---:|
| Initial arm reference | theta = -0.44 deg | theta = 2837 |
| First stable downward hold | alpha = 179.12–179.21 deg | alpha = 2914–2915 |
| Manually held upright | alpha approximately 2.37–6.15 deg | alpha approximately 903–946 |
| Manually held quarter-turn | alpha approximately 89.30–94.83 deg | alpha approximately 1892–1955 |
| Final stable downward hold | alpha approximately 179.56–179.74 deg | alpha approximately 2919–2921 |

During the instructed movement from upright clockwise toward the user's right, displayed alpha increased from approximately 5 deg toward 90 deg. This confirms clockwise-positive alpha for the stated front view. Returning toward downward increased the angle toward 180 deg.

Theta varied roughly from -0.97 to -2.55 deg during the second manual pendulum sequence because the rotating arm moved slightly while handled. It remained within the firmware's 5-degree starting allowance. Before a powered collection trial, place and hold the arm as close to its theta-zero reference as practical, then leave both joints free once collection begins.

Conclusion: the configured encoder conversions are consistent with the user's physical angle conventions. No recalibration is required based on this check. The few-degree error while manually holding upright is consistent with placement uncertainty and does not justify changing the stored zero count from this observation alone.
