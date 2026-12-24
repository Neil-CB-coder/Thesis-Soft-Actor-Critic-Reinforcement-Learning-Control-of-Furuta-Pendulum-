# Targeted Unweighted Upright Refinement — 2026-11-23

## Outcome

The targeted refinement improved the unweighted upright holding result but did not reach the predefined 8-second qualification threshold. No new checkpoint is approved for hardware deployment.

## Method

The refinement restarted from the unchanged V11 retention seed rather than the previously regressed offline-adaptation candidate. It used:

- 8,055 V20 unweighted transitions ending within ±30° upright as deterministic behavior targets;
- all 9,970 weighted V11 transitions for source-policy anchoring;
- retained V11 simulation states for swing-up-policy anchoring;
- very small actor learning rate (`2e-6`);
- early checkpoints at 1, 3, 5, 10, and 25 optimization steps.

This was behavior distillation plus retention regularization. The source critics and source policies were not overwritten.

## Early screen

Only the one-step checkpoint passed the five-seed screen:

| Steps | Unweighted downward balance | Unweighted upright balance | Weighted downward balance | Weighted upright balance | Screen |
|---:|---:|---:|---:|---:|---|
| 1 | 5.094 s | 8.116 s | 9.080 s | 9.534 s | Pass |
| 3 | 5.670 s | 6.994 s | 9.080 s | 9.538 s | Fail |
| 5 | 4.928 s | 6.940 s | 9.080 s | 9.528 s | Fail |
| 10 | 4.916 s | 7.410 s | 9.080 s | 9.542 s | Fail |
| 25 | 5.418 s | 7.014 s | 9.070 s | 9.516 s | Fail |

## Expanded validation of the one-step checkpoint

The one-step candidate then completed 60 deterministic episodes:

- Unweighted downward: 100% success, 0% theta-limit, 2.977 s mean balance
- Unweighted upright: 100% success, 0% theta-limit, 7.648 s mean balance
- Weighted downward: 100% success, 0% theta-limit, 9.079 s mean balance
- Weighted upright: 100% success, 0% theta-limit, 9.552 s mean balance

Compared with the same-seed source baseline, unweighted upright balance improved from 7.157 s to 7.648 s (+0.491 s). It nevertheless remained 0.352 s below the 8-second gate.

## Parameter line search

Scales 0.5, 1.0, 1.5, 2.0, and 3.0 were tested along the successful one-step parameter direction using the same ten unweighted upright seeds. Mean balance times were 7.312, 7.648, 7.411, 7.409, and 7.339 seconds, respectively. No scale passed. This shows that simply strengthening the same correction is not the solution.

## Decision

The targeted work demonstrates measurable improvement without catastrophic forgetting, but the strict holding-time criterion remains unmet. The candidate remains simulation-only. V20 and V11 remain the approved hardware reference actors.

The next defensible technical choice is not more steps along this gradient. It is either:

1. add an explicit condition/payload indicator to a common actor and retrain that architecture, or
2. retain the separate V20 and V11 actors while using protected condition replay and reporting retention at the data/evaluation level.

Either choice should be agreed before further training because it changes how thesis Objective 3 is operationalized.
