# V8 upright-gated theta-centering reward experiment

## Reward change

Only stored hardware replay rewards were relabeled. The original V8 files,
simulation replay rewards, five-state observation, Nano firmware, runtime
safety envelope, and single SAC actor were preserved.

The added hardware reward component was:

```
-2.0 * exp(-0.5 * (alpha_error / 20 deg)^2) * (theta / 100 deg)^2
```

It is strongest during upright stabilization and fades to effectively zero at
the downward position, allowing normal rotary-arm travel during swing-up.

## Replay and update procedure

- 25% retained simulation replay
- 37.5% nominal hardware replay
- 37.5% payload hardware replay
- Payload allocation split equally between near-upright priority and uniform
  payload transitions
- Effective learning rate: 3e-5
- Starting actor: accepted u000005

Seven tests passed, including five-state reward reconstruction and verification
that the upright centering term fades during swing-up.

## Critic-first recalibration

Because rewards changed while the saved critics represented the old reward, the
actor and entropy parameter were frozen during critic recalibration. Exact
parameter comparison confirmed that they did not change.

On one fixed 256-transition diagnostic batch, mean twin-critic TD MSE changed:

| Critic-only updates | Mean fixed-batch TD MSE |
|---:|---:|
| 0 | 17,042 |
| 50 | 15,372 |
| 100 | 15,694 |
| 150 | 15,720 |
| 200 | 15,936 |

The 50-update critic checkpoint was selected for cautious actor adaptation.

## Actor screening after critic recalibration

Positive centering deltas mean more action opposite theta displacement. Every
candidate instead moved in the less-centered direction.

| Online updates | Nominal drift MAE | Guard-centering delta | Near-upright guard delta |
|---:|---:|---:|---:|
| 10 | 0.002027 | -0.001679 | -0.001746 |
| 15 | 0.008986 | -0.006492 | -0.010043 |
| 20 | 0.017953 | -0.012909 | -0.019120 |
| 25 | 0.026806 | -0.017363 | -0.025968 |
| 30 | 0.034281 | -0.019939 | -0.031167 |

## Decision

No checkpoint was promoted or exported for Raspberry Pi deployment. The
critic-first procedure ruled out stale critics as the main explanation. The
stored replay contains too little action diversity in near-upright,
high-theta states to identify a reliable corrective policy from reward
relabeling alone.

The next informative step requires new bounded hardware interaction that
collects corrective transitions near upright, or a separately validated
payload simulation. Repeating offline SAC updates on the same replay is not
recommended.
