# V13 stiction-memory development review

## Decision

Freeze this development candidate for the reserved V2 hardware validation.
This is not yet a validated plant model and must not be used for policy
training until the held-out waveform is reviewed.

## Evidence

- The 12 targeted identification trials were used in the numerical fit.
- The earlier failed validation record was excluded from the numerical fit.
- The reserved V2 validation profile was not run or used in fitting.
- The selected optimizer result converged with no active parameter bounds.
- The Jacobian condition number was 255.44, which is usable for this
  engineering identification problem.
- Mean identification theta RMSE was 1.662 deg.
- Mean identification alpha RMSE was 6.161 deg.
- Mean legacy powered theta RMSE was 3.050 deg.
- Mean passive alpha RMSE was 2.220 deg.
- The positive and negative breakaway regressions had R-squared values of
  0.990 and 0.993.
- The fitted theta stiffness is zero, matching the observed lack of return to
  the mechanical center after a pulse.
- The fitted model adds Stribeck stiction and a 0.07212 s first-order actuator
  state, allowing mixed-pulse path dependence and residual position.

## Limitations

- The distant alternate initialization did not converge within its evaluation
  limit and had a materially worse objective. The selected optimum was,
  however, reproduced exactly by the coarse and final searches.
- Alpha RMSE on the new identification records is higher than theta RMSE.
- Legacy powered theta RMSE is worse than the original isolated-pulse model.
  This tradeoff is retained because the new structure targets the mixed-pulse
  failure that invalidated the earlier candidate.
- No post-hoc numerical validation threshold is introduced. The V2 record
  must be reported against the development distribution and reviewed for
  waveform direction, residual theta, and gross timing errors.

## Validation rule

Run the reserved V2 profile once. Do not refit this frozen candidate using the
result. Accept or reject it in a separate documented decision.
