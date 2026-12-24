# Spring-friction development candidate

This candidate was fitted after the first frozen final validation failed. It uses all available delay, amplitude-sweep, and failed-validation data as model-development evidence. It has no unused validation trial and is not a final validated model.

## Structure

- coupled Furuta theta and alpha joints remain free
- separate effective positive and negative motor gains
- positive PWM dead zone fixed at 48.8 from the amplitude sweep
- negative PWM dead zone fixed at 58.66 from the amplitude sweep
- theta restoring stiffness in the MuJoCo joint
- theta Coulomb friction loss in the MuJoCo joint
- theta and alpha viscous damping

The PWM dead-zone mapping is applied by companion code before the two one-sided MuJoCo actuators. XML alone does not encode this piecewise command transformation.

## Fitted parameters

| Parameter | Value |
|---|---:|
| positive effective gain | 0.3208942 |
| negative effective gain | 0.3614549 |
| theta viscous damping | 0.0471078 |
| alpha viscous damping | 0.001543, fixed |
| theta stiffness | 0.0131064 |
| theta friction loss | 0.00168238 |

All three optimization starts converged to effectively the same parameter vector and cost. The Jacobian condition number is 18.74, and no parameter reached a search boundary.

## Improvement

| Dataset | Earlier model theta RMSE | Spring-friction theta RMSE |
|---|---:|---:|
| short delay | 4.848 deg | 2.309 deg |
| reference delay | 3.086 deg | 1.273 deg |
| long delay | 3.112 deg | 1.559 deg |
| reversed-order magnitude-80 trial | 8.628 deg | 1.512 deg |

For the reversed-order trial, measured final theta shift was +4.922 deg. The frozen asymmetric model predicted -3.908 deg, a dead-zone-only development model predicted +2.037 deg, and this spring-friction model predicts +3.043 deg.

## Decision

Accept this structure as the next development candidate. The restoring stiffness has a plausible interpretation as wiring or drivetrain preload about theta zero, while the friction term allows the displaced arm to remain at rest until motor torque exceeds breakaway torque. This explains why the second pulse returning toward zero is stronger in either pulse order.

Do not call this final validation. Freeze the model, companion actuator map, parameters, input, and pass thresholds before collecting another previously unseen hardware trajectory.
