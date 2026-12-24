# V8 payload hardware-dominant replay with aligned theta guard

## Change evaluated

- Starting actor: accepted u000005
- Replay mixture: 25% retained simulation and 75% hardware
- Hardware reward soft theta guard: starts at ±75 degrees
- Hardware software boundary used by the guard: ±100 degrees
- Guard penalty weight: 3.0 at exactly ±100 degrees
- Terminal penalty: 750
- Original observation normalization retained at ±155 degrees
- Simulation rewards, Nano firmware, runtime safety limits, actor architecture,
  and single-policy control were unchanged

The existing nominal and payload hardware transitions were relabeled from their
stored next observations and actions. Relabeling affected 226 of 7,500 nominal
transitions and 237 of 1,941 payload transitions. Six replay and transition
tests passed, including reward reconstruction from the stored five-state
observation.

## Screening results

Positive guard-centering deltas mean that the deterministic command moved more
strongly opposite the theta displacement. This command convention was checked
against the hardware logs: positive command accelerates positive theta.

| Checkpoint | Success MAE | Near-upright MAE | Nominal drift | Guard-centering delta | Near-upright guard delta | Screen score |
|---|---:|---:|---:|---:|---:|---:|
| u000005 reference | 0.105745 | 0.053935 | 0.000000 | 0.000000 | 0.000000 | 0.159680 |
| guard75 u000025 | 0.106320 | 0.053935 | 0.011117 | -0.002669 | +0.000189 | 0.165813 |
| guard75 u000045 | 0.110742 | 0.053935 | 0.053690 | -0.024193 | -0.040741 | 0.191523 |
| guard75 u000065 | 0.111874 | 0.053937 | 0.084194 | -0.040592 | -0.071589 | 0.207908 |
| guard75 u000085 | 0.111808 | 0.053938 | 0.097986 | -0.040294 | -0.079724 | 0.214740 |
| guard75 u000105 | 0.107947 | 0.053940 | 0.099730 | -0.022987 | -0.065659 | 0.211752 |

## Decision

No checkpoint passed promotion. u000025 was essentially neutral at the
near-upright guard but slightly worse overall. Every later checkpoint increased
nominal drift and produced less center-directed action in the guard region.
None should be deployed to the Raspberry Pi.

The result shows that global theta-guard relabeling alone is insufficient. A
more targeted reward should couple theta centering to the pendulum's upright
state, so the same single SAC policy is free to use rotary-arm travel during
swing-up but is rewarded for returning theta toward zero during stabilization.
