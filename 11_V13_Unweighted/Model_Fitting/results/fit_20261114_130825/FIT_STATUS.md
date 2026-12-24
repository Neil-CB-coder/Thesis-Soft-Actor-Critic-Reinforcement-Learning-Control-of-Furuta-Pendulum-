# V13 unweighted development fit — held-out validation rejected

The model was fitted only to development calibration data and evaluated once on the reserved validation profile. The held-out mixed-pulse response was not reproduced well enough for this candidate to serve as the final high-fidelity V13 training model. Do not use it for policy training or hardware deployment.

- numerically selected post-telemetry delay: 2 sample(s) at 100 Hz
- delay qualification: weakly distinguished; its cost is only 0.0933% below the zero-extra-delay candidate
- positive dead zone: 59.027 PWM
- negative dead zone: 65.369 PWM
- mean powered theta RMSE: 1.543 deg
- mean powered alpha RMSE: 3.602 deg
- mean passive theta RMSE: 0.593 deg
- mean passive alpha RMSE: 2.783 deg

All optimized parameters are inside their search bounds, and all three independent starts converged. Visual review found a remaining structural tradeoff: the model predicts a small transient rotary-arm reaction during passive pendulum decay that the hardware largely suppresses. Increasing theta damping removes that passive motion but substantially worsens the powered-pulse fit. This limitation is retained rather than hidden by an artificial parameter constraint.

Held-out validation: `validation_20261115_121917` completed normally. Theta RMSE was 3.643 deg and alpha RMSE was 5.605 deg. The model failed to reproduce the settled theta sign after the -75 PWM segment. Preserve the candidate and validation record; do not refit with the held-out trial.

Next step: refine the actuator model using development or newly designated identification data, then reserve a different unseen validation sequence for the revised candidate.
