# Final validation result: FAIL

The frozen final-validation run completed normally on September 6, 2026. Firmware identity, encoder references, rest stability, sample timing, pulse timing, and the 30-degree safety cutoff were all valid. The failure is a model-prediction failure, not an incomplete experiment.

## Frozen test

- first pulse: -80 PWM for 0.20 s
- second pulse: +80 PWM for 0.20 s
- measured final theta shift: +4.922 deg
- predicted final theta shift: -3.908 deg
- final theta-shift error: 8.830 deg

The frozen model and parameter hashes recorded before collection match those in `metadata.json` and `assessment.json`. The trial must not be used to refit and then be presented as validation.

## Predeclared checks

| Check | Limit | Result | Status |
|---|---:|---:|---|
| theta RMSE | 2.0 deg | 8.628 deg | FAIL |
| alpha RMSE | 3.0 deg | 1.695 deg | PASS |
| theta velocity RMSE | 12.0 deg/s | 7.892 deg/s | PASS |
| alpha velocity RMSE | 25.0 deg/s | 13.047 deg/s | PASS |
| final theta-shift error | 2.0 deg | 8.830 deg | FAIL |

## Pulse-level evidence

| Segment | Hardware theta change | Model theta change |
|---|---:|---:|
| first pulse powered (-80) | -4.658 deg | -11.518 deg |
| first coast | -2.549 deg | -6.817 deg |
| second pulse powered (+80) | +6.943 deg | +9.037 deg |
| second coast | +5.186 deg | +5.396 deg |

Immediately before the second pulse, hardware theta was -6.943 deg and the model predicted -18.076 deg. The dominant error was already present before the positive pulse began.

## Interpretation

The alpha trajectory remained close enough to pass its angle and velocity criteria. The main model deficiency is the effective command-to-arm response. A fixed pair of positive and negative torque gains fitted at magnitude 100 PWM does not generalize to the reversed, magnitude 80 input.

The result does not uniquely separate PWM dead zone, nonlinear motor/driver gain, breakaway friction, gearbox preload or backlash, and pulse-history effects. A small single-pulse amplitude sweep in both directions is the next diagnostic needed to distinguish these mechanisms. The pendulum should remain free during that sweep; locking it would remove the coupled behavior the thesis model needs to represent.

## Artifact locations

- raw and processed final trial: `data/final_20260906_202842_707635`
- pulse-by-pulse comparison: parent package `results/diagnostics_20260906_202927_372475`
- frozen protocol and thresholds: `PROTOCOL.md`
