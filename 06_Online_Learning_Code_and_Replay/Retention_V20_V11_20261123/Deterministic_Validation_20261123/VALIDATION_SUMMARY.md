# Deterministic Retention Validation Comparison

The candidate completed 60 deterministic episodes and the unchanged baseline completed the same 60 fixed-seed episodes.

| Condition | Start | Baseline balance (s) | Candidate balance (s) | Delta (s) | Candidate success | Candidate theta-limit |
|---|---|---:|---:|---:|---:|---:|
| unweighted_v20 | downward | 3.096 | 3.139 | +0.043 | 100% | 0% |
| unweighted_v20 | upright | 7.157 | 6.786 | -0.371 | 100% | 0% |
| weighted_v11 | downward | 9.080 | 9.079 | -0.001 | 100% | 0% |
| weighted_v11 | upright | 9.548 | 9.557 | +0.009 | 100% | 0% |

## Decision

The candidate passed safety and swing-up retention: every episode captured upright and none reached the theta limit. It did **not** pass the strict overall qualification gate because unweighted upright mean balance was 6.786 s, below the predefined 8 s threshold.

The weakness was partly present in the baseline (7.157 s), but adaptation reduced it by 0.371 s. Therefore, the checkpoint should remain simulation-only and should not replace either current hardware actor.
