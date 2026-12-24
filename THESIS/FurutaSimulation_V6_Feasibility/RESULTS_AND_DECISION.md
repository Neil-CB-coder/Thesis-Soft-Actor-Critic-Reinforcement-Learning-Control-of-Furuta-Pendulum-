# V6 feasibility results and decision

Date: 2026-09-09

## Frozen artifacts

The V5 XML and actuator map were copied without modification.

- XML SHA-256: `d7a6699190d95622931ad5909d21fc16ab184cc1fed7a5aee2999a55eba8493d`
- actuator-map SHA-256: `b5fb81c6be06ec7be2e55c52973b05aa212f068acdfc868c1a5607c82d98601d`

All sensitivity changes were applied to MuJoCo arrays in memory. They did not
overwrite the validated XML.

## Energy correction

The V5 reward assumed a point-mass pendulum. The V6 environment derives the
hinge inertia from the XML:

- pendulum mass: 0.020 kg
- COM distance: 0.147 m
- COM inertia about alpha axis: 0.00014406 kg m^2
- hinge inertia: 0.00057624 kg m^2
- m g l: approximately 0.02884 J
- downward-to-upright potential-energy increase: approximately 0.05768 J
- natural frequency: approximately 7.07 rad/s (1.13 Hz)

V5 used 8.17 rad/s and therefore underrepresented kinetic energy by about 25%.

## Frozen-model search

The CEM search used an eight-second horizon, 0.25-second piecewise normalized
PWM commands, the measured directional dead zones, and the existing 155-degree
hard arm limit. The objective also discouraged arm travel above 110 degrees.

| Search | Closest approach | Maximum arm angle | Upright reached |
|---|---:|---:|---|
| Initial baseline | 59.61 deg | 90.88 deg | No |
| Refined baseline | 42.07 deg | 83.50 deg | No |
| Deeper refinement | 41.33 deg | 92.25 deg | No |

This is stronger evidence than the earlier sinusoidal sweep, but it is not a
proof that no admissible high-resolution feedback or open-loop command exists.

## One-at-a-time sensitivity

The refined baseline command was replayed while changing one parameter at a
time. The first tested values that entered the 10-degree upright zone were:

| Change | First tested successful scale | Closest approach | Maximum arm angle |
|---|---:|---:|---:|
| Increase motor torque | 1.075 | 9.06 deg | 91.32 deg |
| Reduce arm damping | 0.80 | 0.01 deg | 103.27 deg |
| Reduce pendulum damping* | 0.75 | 0.52 deg | 94.54 deg |

`*` The 0.75 pendulum-damping replay used the command optimized at scale 0.50.

Removing theta stiffness did not help this command. At zero stiffness its
closest approach worsened from 42.07 to 50.46 degrees. This does not establish
that the fitted linear stiffness extrapolates correctly to large arm angles.

## Combined sensitivity

Small combined changes also crossed the threshold:

- arm damping 0.95 and motor torque 1.05: 9.76-degree closest approach;
- arm damping 0.90 and motor torque 1.05: 0.38-degree closest approach;
- arm damping 0.85 and motor torque 1.025: 0.19-degree closest approach.

The 0.95 damping / 1.05 torque case stayed within 93.06 degrees of arm travel.

## Capture condition

The smallest tested successful cases entered the upright zone with low
pendulum velocity:

| Case | Alpha error | Alpha velocity | Theta | Theta velocity |
|---|---:|---:|---:|---:|
| Motor torque 1.075 | 9.06 deg | -11.44 deg/s | -85.28 deg | -232.82 deg/s |
| Theta damping 0.80 | 0.01 deg | +11.81 deg/s | -99.31 deg | -171.90 deg/s |
| Damping 0.95 + torque 1.05 | 9.76 deg | -13.90 deg/s | -86.64 deg | -236.97 deg/s |

The pendulum is capturable by the alpha criteria, but the arm is still moving
quickly. A complete swing-up objective must reward arm braking before handing
control to the already learned upright behavior.

## Decision

Do not replace the validated XML with an arbitrary lower-damping or
higher-torque model. The validation trials covered about 10 degrees of arm
motion, about 60 deg/s arm speed, about 63 deg/s pendulum speed, and PWM up to
approximately 100. Swing-up uses a much larger regime.

The next hardware validation should identify the high-speed torque/damping
curve. Until that measurement exists, a V6 training experiment can represent
the uncertainty explicitly and use the optimized trajectories as demonstration
data. Deployment can still use one SAC actor for both swing-up and balance.

Recommended V6 training changes after the high-speed check:

1. use the corrected XML-based energy calculation;
2. add a braking/capture reward for alpha near upright and large theta velocity;
3. use angle-error bands that advance based on measured success rather than
   elapsed training steps;
4. seed replay with feasible trajectory transitions;
5. keep downward trials well represented in replay;
6. retain the hard theta termination and add an action safety filter near the
   arm boundary;
7. train far beyond 127 episodes only after a feasible nominal model is chosen.

