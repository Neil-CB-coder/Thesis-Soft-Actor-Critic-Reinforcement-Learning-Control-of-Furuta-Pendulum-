# V8 payload hardware-dominant replay ladder

## Purpose

Test whether increasing hardware replay exposure transfers the useful seed 13
and seed 15 swing-up behavior into the deterministic SAC policy while retaining
the original V8 nominal behavior.

## Starting point

- Actor and optimizer state: accepted payload checkpoint u000005
- Batch 03 was imported without a gradient update
- Retained replay: 90,000 simulation, 7,500 nominal hardware, and 1,941
  payload hardware transitions
- Single SAC actor retained; no hybrid controller or runtime rule was added

## Hardware-dominant update batch

Each 256-transition gradient batch contained:

- 64 retained simulation transitions (25%)
- 96 nominal hardware transitions (37.5%)
- 96 payload hardware transitions (37.5%)
- Within the payload allocation: 48 near-upright priority and 48 uniform
  payload transitions

The effective actor, critic, and entropy learning rates remained 3e-5.

## Results

| Checkpoint | Successful-trajectory MAE | Near-upright MAE | Nominal drift MAE | Seed 13/15 deterministic reversals | Screen score |
|---|---:|---:|---:|:---:|---:|
| u000005 reference | 0.105745 | 0.053935 | 0.000000 | 2/2 | 0.159680 |
| hw75 u000025 | 0.106184 | 0.053935 | 0.008930 | 2/2 | 0.164584 |
| hw75 u000045 | 0.109668 | 0.053936 | 0.050747 | 2/4 | 0.188978 |
| hw75 u000065 | 0.112144 | 0.053936 | 0.080739 | 4/4 | 0.206450 |
| hw75 u000085 | 0.112017 | 0.053939 | 0.093974 | 4/4 | 0.212943 |
| hw75 u000105 | 0.109491 | 0.053940 | 0.098529 | 4/4 | 0.212695 |

All recorded losses remained finite and all five replay and transition tests
passed. No checkpoint improved both successful-trajectory action matching and
near-upright action matching relative to u000005. Later checkpoints increased
nominal-policy drift. No candidate was promoted for Raspberry Pi deployment.

## Important diagnosis

Increasing hardware exposure alone did not fix the deterministic swing-up. The
near-upright deterministic actions remained nearly unchanged, indicating that
the actor is saturated on those states.

The retained V8 training reward uses a 155-degree theta limit and begins its
soft theta guard at 130 degrees. The actual hardware commissioning envelope
stops at 100 degrees, so the hardware can never enter the original 130-degree
soft-guard region. Hardware failures therefore receive the abrupt terminal
penalty at 100 degrees without an aligned soft penalty leading up to that
limit. The next adaptation revision should align the online hardware reward's
theta guard with the real 100-degree software boundary while preserving the
existing five-state observation normalization and firmware limits.

## Decision

Keep u000005 as the accepted reference. Preserve the hardware-dominant
checkpoints as experimental artifacts, but do not deploy them.
