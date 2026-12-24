# V8 online-learning phase plan

## Fixed starting point

- Policy family: one Soft Actor-Critic policy for swing-up and stabilization.
- Offline seed: V8 checkpoint at simulation step 260,000.
- Full training checkpoint: `step_000260000.pt`.
- Deployment actor: `actor_v8_step260000.npz`.
- Full-checkpoint SHA-256:
  `E44CA951E024CCC63E1E4A70F1F8C928FC095833364E97BB2438FCD9B886294B`.
- Deployment-actor SHA-256:
  `261184D653992568CF28116C7086242A94962D74EC42EF9A17A83ED410EB6DAD`.
- Nominal hardware baseline: ten deterministic trials collected on 2026-10-07.

The original step-260,000 files remain immutable. Adapted checkpoints and
actors receive new condition, batch, and step identifiers.

## Execution architecture

Use episodic online adaptation. The Raspberry Pi performs the 100 Hz control
loop and writes a complete hardware trace. After the Nano is disarmed, the
learning process converts the trace into transitions and performs SAC updates.
The updated actor is exported and installed before the next training episode.
No gradient update runs inside the armed real-time control loop.

This is online learning because real hardware transitions update the policy in
sequence during the experiment. Deterministic evaluation episodes are kept out
of the training replay buffer so they remain unbiased measurements.

## Required state, action, and terminal semantics

The online learner must preserve the V8 definitions exactly:

1. Observation order:
   `[theta / 155 deg, sin(alpha), cos(alpha), theta_dot / 400 deg/s,
   alpha_dot / 800 deg/s]`.
2. Policy action: scalar in `[-1, 1]`; deployment maps it to the configured PWM
   limit.
3. A transition pairs state at sample `t`, the action applied over the next
   control interval, reward for that interval, and state at sample `t+1`.
4. Nano fault, encoder fault, watchdog stop, user emergency stop, software theta
   limit, and firmware theta limit are terminal events. Safety terminations must
   not be treated as ordinary time-limit truncations.
5. Reward calculation must use the same units, angle convention, V8 weights,
   theta guard, and terminal theta-limit penalty as offline training.

## Replay retention for thesis Objective 3

The original V8 replay buffer has capacity 120,000 and uses circular overwrite.
That alone does not guarantee retention of earlier hardware conditions. The
online implementation therefore needs condition labels and protected quotas:

- retain a representative simulation subset to limit catastrophic forgetting;
- retain all early hardware transitions while the hardware dataset is small;
- when a condition quota becomes full, use condition-local reservoir sampling;
- draw mixed mini-batches from simulation and every completed hardware
  condition;
- save the replay contents and sampling metadata in every online checkpoint.

Suggested condition order:

1. nominal, no payload and no external disturbance;
2. payload condition 1;
3. payload condition 2;
4. defined disturbance condition or conditions;
5. final mixed-condition retention evaluation.

The exact payload values and disturbance protocol must be frozen in the thesis
test matrix before those conditions begin.

## Experimental cycle

For each condition:

1. Run a deterministic pre-adaptation evaluation block and do not train from it.
2. Run a defined block of stochastic training episodes with the same safety
   envelope.
3. Append valid transitions with condition and episode identifiers.
4. Update the SAC networks while the motor is disarmed.
5. Save a full numbered checkpoint and export its deterministic actor.
6. Run the same deterministic evaluation block.
7. Compare swing-up time, swing-up success rate, stabilization time, balance
   time, theta-limit rate, and faults.
8. Advance only if the safety gate and rollback criteria pass.

## Work that must be completed before the first online update

- Build and test the CSV-to-transition converter.
- Extend the actor export with the SAC `log_std` head. Training episodes sample
  the learned stochastic policy; deterministic evaluation episodes use its mean.
  Record the sampled action, post-envelope command, and applied PWM separately.
- Build the condition-aware replay store and sampler.
- Build a resume path from the full V8 step-260,000 checkpoint.
- Add numbered checkpoint, actor export, manifest, and rollback handling.
- Add a dry-run mode that computes transitions, rewards, and proposed updates
  without commanding the motor.
- Validate reconstructed observations and rewards against simulation unit cases.
- Freeze the training/evaluation episode counts and condition test matrix.

The first implementation milestone is an offline dry run using copies of the ten
nominal baseline logs. No adapted actor should be deployed until that dry run
passes transition alignment, reward, terminal-event, checkpoint, and export
checks.

## Status on 2026-10-12

The offline dry run is complete. Transition alignment, exact reward equivalence,
condition replay, full-checkpoint restoration, stochastic actor export, and an
unsaved one-update probe passed. The next gate is the Raspberry Pi online runtime
and its motor-off verification. See `DRY_RUN_REPORT_2026-10-12.md`.
