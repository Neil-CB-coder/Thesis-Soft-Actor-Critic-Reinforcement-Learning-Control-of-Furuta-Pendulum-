# V20/V11 Offline Retention Adaptation — 2026-11-23

## Outcome

The controlled offline retention run completed successfully. Four candidates passed the dual-condition regression gate. The selected checkpoint is:

`candidate_u001000_a0125.pt`

- SHA-256: `2A7532E0C7B9F24A7BC39AE6FB0E8C75CD23E1A7B7E02346B4EEA5256C281FDE`
- 2,000 critic-only warm-up updates preceded adaptation.
- The selected candidate was evaluated after 1,000 adaptation updates.
- Only 125 actor updates occurred because the actor was updated once every eight replay updates.
- Actor action-MSE from the frozen source policy was `7.9626e-09`, far below the `1e-4` ceiling.

## Deterministic simulation comparison

Five fixed-seed, downward-start episodes were evaluated per condition at every checkpoint.

| Metric | Baseline unweighted | Selected unweighted | Baseline weighted | Selected weighted |
|---|---:|---:|---:|---:|
| Swing-up success | 100% | 100% | 100% | 100% |
| Mean balance time | 4.598 s | 4.988 s | 9.054 s | 9.052 s |
| Theta-limit termination rate | 0% | 0% | 0% | 0% |

The selected candidate improved unweighted mean balance by 0.390 s while effectively preserving the weighted result. Later candidates were not selected because their unweighted mean balance time decreased:

- 500 updates / 62 actor updates: 4.846 s
- 1,000 updates / 125 actor updates: **4.988 s**
- 1,500 updates / 187 actor updates: 4.730 s
- 2,000 updates / 250 actor updates: 4.460 s

This demonstrates that longer offline adaptation was not automatically better and that checkpoint selection was necessary.

## Retention method

Every 256-transition replay batch contained approximately:

- 128 retained V11 simulation transitions
- 64 V20 unweighted hardware transitions
- 64 V11 weighted hardware transitions

The source V11 actor was frozen as an anchor. Critics were updated first without changing the actor. Actor updates then used a learning rate of `2e-7`, occurred once per eight critic updates, and were regularized toward the source actor. No source checkpoint or RPi deployment package was overwritten.

## Expanded validation status

An expanded fixed-seed validation was subsequently completed with 20 downward-start and 10 upright-start episodes per condition (60 candidate episodes total), plus the same 60 episodes for the unchanged baseline. Every candidate episode achieved swing-up/capture, none reached the theta limit, and weighted performance was retained. However, unweighted upright mean balance was 6.786 s, below the predefined 8 s gate and 0.371 s below the same-seed baseline.

The selected checkpoint therefore remains a **simulation research candidate that failed the expanded holding-time gate**, not an RPi deployment actor. It must not replace V20 or V11 on hardware in its current form.

For thesis reporting, distinguish the following:

1. Retention implemented: protected replay groups and balanced sampling.
2. Adaptation performed: critic and sparse anchored actor updates were executed.
3. Safety and swing-up retention verified in simulation: 100% capture and 0% theta-limit terminations across all expanded groups.
4. Full simulation qualification not achieved: unweighted upright holding time failed the strict threshold.
5. Hardware retention not tested because the expanded simulation gate blocked promotion.
