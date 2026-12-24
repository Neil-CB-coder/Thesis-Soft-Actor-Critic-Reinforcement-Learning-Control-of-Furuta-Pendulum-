# Payload 50 g at 250 mm: elite-trajectory replay experiment

## Purpose

This experiment tested whether emphasizing the five best stochastic hardware trajectories could improve deterministic payload swing-up without replacing the single SAC policy or changing the Nano firmware.

The elite episodes were exploration seeds 13, 15, 20, 23, and 24. Together they provided 788 transitions and 77 states within 20 degrees upright. Ten non-elite episodes provided 1,170 explicit failure transitions. The original uniform payload replay remained intact.

## Replay design

Two profiles were screened. Both retained 25% simulation and 75% hardware per batch.

### Elite50

For a 256-transition update batch:

- simulation: 64
- nominal hardware: 96
- elite payload trajectories: 48
- uniform payload history: 24
- non-elite theta-limit trajectories: 24

### Elite75

For a 256-transition update batch:

- simulation: 64
- nominal hardware: 96
- elite payload trajectories: 72
- uniform payload history: 12
- non-elite theta-limit trajectories: 12

No source transitions were deleted. The accepted u000005 actor remained unchanged while the critics were recalibrated.

## Critic recalibration

For Elite50, mean twin TD MSE on one fixed stratified batch decreased from 79,708.832 before recalibration to 71,780.262 after 100 critic-only updates. Critic-100 was used for the actor ladders.

## Actor screening result

Elite50 candidates u6 through u30 did not beat the accepted u000005 reference screen score. The earliest candidates produced very small elite-trajectory improvements, but nominal drift outweighed those gains. Later candidates degraded elite-trajectory imitation.

Elite75 produced progressively better elite-trajectory imitation through u10. At u10:

- elite-trajectory action MAE improved by 0.000761 relative to u000005;
- nominal deterministic-action drift MAE was 0.003687;
- near-upright imitation was effectively unchanged;
- guard and near-upright guard centering both improved;
- deterministic action reversals remained only 2 to 3 per elite episode, compared with 9 to 17 recorded reversals in the strongest stochastic trajectories.

The nominal-drift penalty remained larger than the elite-imitation gain, so no candidate passed the offline promotion screen.

## Decision

**No elite-replay candidate is approved for hardware deployment.** The accepted u000005 actor remains the deployed reference.

Selecting and oversampling the best trajectories is valid and is now implemented, but replay selection alone does not make SAC clone the successful sampled actions. SAC updates the actor through the learned critic. A future method must explicitly strengthen the relationship between high-return elite actions and the deterministic actor, such as a carefully bounded advantage-weighted or behavior-cloning auxiliary term. That would be a new algorithmic change and requires a separate design decision before implementation.
