# SAC Construction Notes

## Fixed physical and convention inputs

- Model: frozen coupled-validation V2 XML.
- Action: normalized PWM command in `[-1, 1]`.
- Measured drive map: positive dead zone 48.8 PWM and negative dead zone
  58.66 PWM, followed by the two identified directional motor gains in the XML.
- State: `[theta, alpha, theta_dot, alpha_dot]` in radians and radians per
  second.
- Alpha convention: zero upright, approximately +/-180 degrees downward,
  positive in the calibrated clockwise direction.
- Theta convention: zero at the centered home position.
- Controller interval: 0.010 seconds (five 0.002-second MuJoCo steps).

## Training environment

- Episode duration: 10 seconds, or 1,000 policy steps.
- Arm travel bound: +/-155 degrees, matching the proposal's approximately
  310-degree prototype envelope.
- Initial conditions: the existing randomized distribution near the downward
  pendulum position is retained.
- A simulated episode terminates at the arm bound. A -150 terminal reward is
  added at that event. With gamma 0.99 this makes deliberate early termination
  worse than remaining near the downward state, avoiding a termination shortcut.

## Reward

The proposal's single-policy structure is retained:

```text
r = w1*cos(alpha)
    - w2*theta^2
    - w3*theta_dot^2
    - w4*alpha_dot^2
    - w5*u^2
```

Selected initial weights:

| Term | Weight |
| --- | ---: |
| Upright `cos(alpha)` | 1.000 |
| Arm travel `theta^2` | 0.050 |
| Arm speed `theta_dot^2` | 0.005 |
| Pendulum speed `alpha_dot^2` | 0.001 |
| Control effort `u^2` | 0.001 |

These values keep the upright term dominant while allowing the velocity needed
for swing-up. They are the first controlled training configuration and should
be revised only from logged training/evaluation evidence.

## SAC and run configuration

- Two 256-unit hidden layers in the actor and each critic.
- Twin critics and Polyak target critics.
- Automatic entropy-temperature tuning.
- Learning rates: 0.0003 for actor, critics, and entropy temperature.
- Discount `gamma = 0.99`; target update `tau = 0.005`.
- Full run: 500,000 environment steps, 10,000 random warm-up steps, 250,000
  transition replay capacity, 256-sample batches, one update per environment
  step after warm-up.
- Evaluation and checkpoint interval: 25,000 environment steps.

## Evaluation artifacts

Every deterministic evaluation defaults to ten independent trials and saves:

- theta, alpha, theta velocity, and alpha velocity;
- normalized action, requested/applied PWM, and effective directional controls;
- reward, upright/stable flags, and simulated safety-bound activations;
- swing-up success rate and its Bernoulli standard deviation;
- swing-up time, stabilization time, balance time, and cumulative reward with
  mean and population standard deviation;
- per-step CSV, per-episode CSV, JSON summary, and progress plot.

## Checkpoint and resume behavior

Each checkpoint contains the policy, both critics, both target critics, all
optimizers, entropy temperature, replay buffer, counters, configuration, and
random-number states. Resume starts a fresh simulation episode, while preserving
all stored transitions and learned state.

## Hardware boundary

This construction and offline training operate only in MuJoCo. They do not open
a serial port or command the motor. Hardware deployment remains a later stage
after the offline policy meets the simulation evaluation criteria.
