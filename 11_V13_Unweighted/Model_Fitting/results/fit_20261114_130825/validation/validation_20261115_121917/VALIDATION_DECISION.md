# V13 held-out validation decision

## Decision

Reject `fit_20261114_130825` as the final high-fidelity plant model for V13 policy training. Preserve it as a documented development candidate and validation result.

This is an engineering model-selection decision, not a claim that a preregistered statistical threshold failed. No numerical acceptance threshold was specified before the held-out trial was observed.

## Evidence

- The validation trial completed normally with 599 samples, no firmware fault, and the intended +90, -75, and +70 PWM sequence.
- Theta RMSE was 3.643 deg. This is 2.36 times the development mean and slightly above the largest development-trial theta RMSE of 3.364 deg.
- Alpha RMSE was 5.605 deg. This is within the observed development maximum of 7.358 deg but 1.56 times the development mean.
- After the +90 PWM pulse, mean hardware theta was +10.54 deg while the model predicted +6.41 deg.
- After the -75 PWM pulse, hardware crossed to -3.37 deg while the model remained at +3.37 deg. The model therefore missed both the magnitude and the sign of the settled rotary-arm state.
- After the final +70 PWM pulse, hardware settled near +2.02 deg while the model remained near +4.96 deg.
- Hardware alpha retained path-dependent offsets after the mixed pulses, while the model returned close to 180 deg.

## Interpretation

The direction-dependent gains and static dead-zone map reproduce isolated pulses reasonably, but the held-out mixed sequence exposes memory-dependent behavior that the present actuator model does not represent. Likely contributors are breakaway/stiction, zero-PWM holding behavior, backlash or hysteresis, and pendulum-joint static friction or calibration bias.

## Next model-development rule

Do not use this validation trial for refitting. Refine the model structure using existing development data and, if needed, newly designated identification profiles. Before fitting a revised candidate, define and reserve a different unseen validation sequence for that revised model.
