# V8 Delay-Aware Unweighted Experiment

## Purpose

Test whether explicitly observing the commands waiting in the hardware command
pipeline improves the original no-payload V8 policy's near-upright jitter.

This is an experimental branch. It does not replace or modify the validated V8
260,000-step checkpoint or its Raspberry Pi deployment package.

## Controlled comparison

The following settings are copied from the archived V8 training configuration:

- no-payload `hardware_supported_v3` plant
- original V8 reward weights
- original initialization distribution and curriculum
- 10-second episodes
- 155-degree training termination and 130-degree soft guard
- SAC architecture, optimizer settings, replay capacity, and evaluation schedule

The only semantic changes are:

- a fixed two-step command delay (`20 ms` at the 100 Hz control rate)
- two pending normalized commands appended to the observation
- a new random seed, so the run cannot overwrite or masquerade as V8

The actor therefore has seven inputs rather than V8's five and must be trained as
a separate policy. It remains one SAC actor for both swing-up and stabilization.

## Acceptance comparison

Compare the best checkpoint against V8 step 260,000 using matched deterministic
seeds and the same no-payload model. Report:

1. swing-up success rate and swing-up time
2. stabilization and balance time
3. maximum and RMS arm angle while upright
4. RMS pendulum angle error while upright
5. RMS PWM, command-to-command PWM change, and PWM sign reversals while upright
6. theta-guard and theta-limit activation rates

Delay awareness is considered useful only if it preserves reliable swing-up and
reduces near-upright motion/command jitter. Simulation success does not authorize
hardware deployment; a separate staged commissioning package is required.

## Continued training

The first run completed at 270,000 steps. Its final checkpoint achieved reliable
swing-up and intermittent balance, but one of the independent final-evaluation
episodes reached the theta limit. Training therefore resumes from the complete
270,000-step checkpoint and replay buffer through a 400,000-step ladder. The
reward, environment, delay, safety envelope, network, optimizer, and replay
capacity remain unchanged. Checkpoint selection prioritizes safety and balance;
the final checkpoint is not automatically considered the best.
