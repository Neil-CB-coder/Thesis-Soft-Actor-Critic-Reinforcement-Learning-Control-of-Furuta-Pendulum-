# Asymmetric drive candidate assessment

The short and reference delay profiles were used for identification. The long profile remained untouched until holdout validation.

## Fitted values

- positive effective gain: 0.2548935
- negative effective gain: 0.3229357
- negative/positive gain ratio: 1.26694
- theta viscous damping: 0.0626829
- alpha viscous damping: 0.001543 (fixed)
- Jacobian condition number: 19.87
- parameter search boundary reached: no

All three optimization starts converged to effectively the same parameters and cost.

## Long-delay holdout

| Quantity | Symmetric candidate RMSE | Asymmetric candidate RMSE |
|---|---:|---:|
| theta | 3.112 deg | 0.968 deg |
| alpha | 2.081 deg | 1.688 deg |
| theta velocity | 8.478 deg/s | 7.163 deg/s |
| alpha velocity | 18.229 deg/s | 15.433 deg/s |

Measured final theta shift was -3.867 deg. The symmetric candidate predicted -0.012 deg; the asymmetric candidate predicted -4.894 deg.

## Decision

The asymmetric candidate is accepted for the next model-development step because it generalizes to the untouched long-delay trial and captures the persistent residual arm displacement. The two gains are effective command-to-torque coefficients for the complete motor/driver path; they should not be reported as bare motor torque constants.

This is not the final thesis validation. Freeze the selected structure and parameters before collecting a fresh validation input that is not used for any further fitting.
