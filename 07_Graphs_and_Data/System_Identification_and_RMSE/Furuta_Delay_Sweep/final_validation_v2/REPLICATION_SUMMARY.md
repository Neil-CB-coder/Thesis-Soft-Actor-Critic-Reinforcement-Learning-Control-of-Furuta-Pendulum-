# Frozen Final Validation V2 Replication

Date: 2026-09-06

The spring-friction Furuta model was evaluated twice with the same frozen XML,
actuator map, parameters, simulator code, three-pulse input, and acceptance
limits. Neither trial was used for refitting. Both trials completed without the
30 degree theta cutoff and passed every locked criterion.

## Results

| Metric | Limit | First validation | Independent retest | Retest result |
|---|---:|---:|---:|---|
| Theta RMSE | 2.0 deg | 1.5539 deg | 0.8398 deg | PASS |
| Alpha RMSE | 3.0 deg | 0.9527 deg | 0.9022 deg | PASS |
| Theta velocity RMSE | 12.0 deg/s | 4.7328 deg/s | 4.3969 deg/s | PASS |
| Alpha velocity RMSE | 25.0 deg/s | 7.8058 deg/s | 7.8983 deg/s | PASS |
| Final theta-shift error | 2.0 deg | 1.1406 deg | 0.3008 deg | PASS |

The retest began at theta = 0.2637 deg and alpha = 180.0879 deg. Both measured
angles were stationary during the preflight window. Its measured final theta
shift was 6.0645 deg and its frozen model prediction was 6.3652 deg.

## Frozen artifact hashes

- Model: `d7a6699190d95622931ad5909d21fc16ab184cc1fed7a5aee2999a55eba8493d`
- Parameters: `956364a0a19dee5b3bdba77bc1cd6b0950815d966d844d73250bc2e19ae50a5d`
- Actuator map: `b5fb81c6be06ec7be2e55c52973b05aa212f068acdfc868c1a5607c82d98601d`
- Simulator code: `8f42daeb4ca884b86f093b6d02c762da465ae27bc01c016a1cbc63d47281ad3c`

## Trial records

- First validation: `final_v2_20260906_212525_904513`
  - Trial SHA-256: `2eda8a41f9b13ae900ec34d990e4e093e4f88ff113621dd720ad65ae0b388096`
- Independent retest: `final_v2_20260906_220453_936450`
  - Trial SHA-256: `c031c5a0d1e3c90fecf9ffa65d0d35bae113fc74f17f2797ddd9d21276e03b21`

## Interpretation

The two independent passes support using this model as the validated coupled
simulation candidate for the next software stage. The XML must be used together
with the companion asymmetric PWM dead-zone mapping; the XML alone does not
represent the measured actuator behavior.
