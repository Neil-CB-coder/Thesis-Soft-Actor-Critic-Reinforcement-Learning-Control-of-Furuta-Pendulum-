# V13 stiction-memory development candidate

This candidate uses development records only. The reserved V2 validation has not been run.

- identification theta RMSE: 1.662 deg
- identification alpha RMSE: 6.161 deg
- legacy powered theta RMSE: 3.050 deg
- passive alpha RMSE: 2.220 deg
- positive dead zone: 46.377 PWM
- negative dead zone: 44.753 PWM
- actuator time constant: 0.07212 s
- Jacobian condition number: 255

Next step: inspect residuals and parameter identifiability. Freeze or reject the candidate before running validation_v2.
