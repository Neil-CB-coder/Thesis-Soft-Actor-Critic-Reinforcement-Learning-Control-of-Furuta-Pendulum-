# V13 Stribeck refinement — rejected

Development data only. The previous validation was excluded from the numerical fit and validation_v2 remains unseen.

- powered theta RMSE: 1.589 deg
- powered alpha RMSE: 3.215 deg
- passive theta RMSE: 0.663 deg
- passive alpha RMSE: 2.886 deg
- dynamic theta friction: 0.00001859
- static theta friction: 0.00031232
- transition velocity: 0.030 rad/s

Decision: reject this refinement. It does not materially improve the rejected idle-friction model, powered theta and passive theta remain worse than the original candidate, and the selected Jacobian condition is about 703. The current isolated-pulse dataset is insufficient to identify the observed memory-dependent actuator behavior.

Next step: collect targeted coast, reversal-memory, and breakaway development profiles. Keep validation_v2 reserved and unseen.
