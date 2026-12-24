# Payload 50 g at 250 mm: conservative all-hardware update

## Hardware evidence added

Batch 07 contains exploration seeds 46 through 55 at a 5-second cap. It adds 1,424 transitions. Nine episodes terminated at the 100-degree software theta limit. Seed 46 completed five seconds and crossed upright, but its longest continuous residence was only 0.06 seconds within 10 degrees and 0.13 seconds within 20 degrees. The payload logs therefore provide failure and swing-through evidence, not stable balance demonstrations.

The accepted `u000005` checkpoint was preserved. Batches 03 through 07 were appended to its condition-aware replay, producing 7,472 payload transitions and 7,500 nominal hardware transitions alongside 90,000 retained simulation transitions.

## Conservative update

The critics received 100 frozen-actor recalibration updates with 25% simulation, 37.5% nominal hardware, and 37.5% payload hardware per batch. Mean twin TD MSE on a fixed 384-transition stratified batch decreased from 31,064.01 to 28,796.96.

The actor then received five bounded updates. Each update combined normalized SAC loss with:

- advantage-weighted behavior preservation from 664 measured nominal V8 transitions that remained within 20 degrees upright at both ends of the transition;
- maximum theta of 80 degrees;
- maximum theta and alpha speeds of 200 degrees per second;
- an anchor to the accepted `u000005` deterministic actor.

No reward definition, Nano firmware, runtime safety envelope, state definition, or hybrid controller was introduced.

## Offline screening

The replay-state screen selected `u000010`. Relative to accepted `u000005`, it had:

- nominal deterministic-action drift MAE: 0.001836;
- guard centering improvement: 0.000460 normalized action;
- near-upright guard centering improvement: 0.001700 normalized action;
- unchanged sign agreement on the retained successful trajectories to practical precision.

## MuJoCo gate

Both policies were evaluated on the same 20 downward-start and 20 upright-start deterministic trials.

For downward starts, both achieved 100% swing-up success with zero theta-limit and zero theta-guard activations. Candidate balance time changed from 7.543 to 7.539 seconds, cumulative reward from 3797.29 to 3796.15, and mean maximum theta from 83.45 to 83.09 degrees.

For upright starts, both achieved 100% success, 9.8795 seconds mean balance time, and zero theta-limit or theta-guard activations. The candidate changed mean maximum theta from 37.24 to 37.54 degrees.

## Deterministic hardware gate

The separately packaged `u000010` candidate was evaluated once with the 50 g payload at 250 mm. It terminated at the 100-degree software theta limit after 1.044 seconds. Theta ranged from -62.31 to +101.78 degrees, the pendulum came no closer than 74.09 degrees to upright, and it spent no samples within either 20 or 10 degrees upright.

The retained `u000005` deterministic payload baseline also terminated at the software theta limit, after 1.063 seconds, but reached 68.29 degrees from upright. The conservative candidate therefore produced no new useful behavior and was slightly worse on closest approach.

## Decision

**Reject `u000010` for hardware deployment.** The accepted `u000005` actor remains unchanged. The failed deterministic evaluation is excluded from training replay, as required by its metadata. Additional replay weighting or longer hardware episodes are not justified by this result because neither the elite-replay experiment nor the conservative behavior-preservation experiment improved deterministic payload behavior.
