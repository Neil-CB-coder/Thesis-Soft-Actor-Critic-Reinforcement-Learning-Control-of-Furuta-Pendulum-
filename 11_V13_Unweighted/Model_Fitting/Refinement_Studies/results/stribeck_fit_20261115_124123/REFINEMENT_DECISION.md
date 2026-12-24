# Stribeck refinement decision

## Decision

Reject the Stribeck theta-friction refinement and do not run validation_v2 for it.

## Evidence

- Powered theta RMSE is 1.589 deg versus 1.543 deg for the original candidate.
- Passive theta RMSE is 0.663 deg versus 0.593 deg for the original candidate.
- Powered alpha RMSE improves to 3.215 deg, but this benefit is almost identical to the already rejected idle-friction refinement.
- The best objective changes only from 0.60398 to 0.60369 relative to the idle-friction refinement.
- The selected Jacobian condition is about 703 and different initializations reach materially different local minima.

The available isolated pulses do not uniquely identify a velocity-dependent friction law. Additional development excitation is required before another structural fit.
