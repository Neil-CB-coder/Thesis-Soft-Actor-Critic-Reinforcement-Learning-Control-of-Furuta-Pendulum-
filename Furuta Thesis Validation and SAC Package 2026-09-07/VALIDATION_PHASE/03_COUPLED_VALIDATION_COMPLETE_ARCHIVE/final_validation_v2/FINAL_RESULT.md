# Final coupled validation V2: PASS

The frozen spring-friction Furuta model passed its independent hardware validation on September 6, 2026. The test used an input sequence that was not included in model fitting.

## Frozen input

- +90 PWM from 0.75 to 0.90 seconds
- -75 PWM from 1.75 to 1.95 seconds
- +70 PWM from 2.75 to 2.90 seconds

The firmware completed the full six-second recording without triggering the 30-degree theta cutoff. The preflight state was stable at theta +1.758 degrees and alpha 179.385 degrees.

## Results

| Metric | Frozen maximum | Measured error | Result |
|---|---:|---:|---|
| theta RMSE | 2.0 deg | 1.554 deg | PASS |
| alpha RMSE | 3.0 deg | 0.953 deg | PASS |
| theta velocity RMSE | 12.0 deg/s | 4.733 deg/s | PASS |
| alpha velocity RMSE | 25.0 deg/s | 7.806 deg/s | PASS |
| final theta-shift error | 2.0 deg | 1.141 deg | PASS |

Measured final theta shift was +4.519 degrees. The frozen model predicted +5.660 degrees.

## Traceability

- firmware identity: `FINAL_VALIDATION_V2`
- model SHA-256: `d7a6699190d95622931ad5909d21fc16ab184cc1fed7a5aee2999a55eba8493d`
- parameters SHA-256: `956364a0a19dee5b3bdba77bc1cd6b0950815d966d844d73250bc2e19ae50a5d`
- actuator map SHA-256: `b5fb81c6be06ec7be2e55c52973b05aa212f068acdfc868c1a5607c82d98601d`
- simulator code SHA-256: `8f42daeb4ca884b86f093b6d02c762da465ae27bc01c016a1cbc63d47281ad3c`
- hardware trial SHA-256: `2eda8a41f9b13ae900ec34d990e4e093e4f88ff113621dd720ad65ae0b388096`

The exact machine-readable result is in `data/final_v2_20260906_212525_904513/assessment.json`. Raw counts and PWM commands are preserved in `raw.csv`; calibrated angles and derived velocities are preserved in `trial.csv`.

## Interpretation

This result validates the frozen model for the stated coupled trajectory and predefined error limits. The validated implementation consists of the XML together with the companion direction-dependent dead-zone map; the XML alone does not reproduce the input transformation.

No parameters may be refitted using this validation trial while retaining its status as independent validation.
