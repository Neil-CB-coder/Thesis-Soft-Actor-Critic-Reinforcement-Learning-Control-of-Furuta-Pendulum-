# V8 Online Learning: Nominal Phase Acceptance

Date: 2026-10-15  
Condition: `nominal_no_payload`  
Accepted checkpoint: `checkpoints/v8_online_nominal_u000003.pt`  
Checkpoint SHA-256: `293159C1205F8B8F80E339C4EF28CFCAF8DFCB5E885C5F0A6105F532CC855B29`  
Exported actor: `rpi_runtime/actor_v8_online_nominal_u000003.npz`  
Actor SHA-256: `2260FD29757AAC1ECCEE5FD36A2B56CD8C27D1761D6B55D27DFC257043FE4E5C`

## Replay state

- Simulation transitions retained: 90,000
- Hardware transitions seen cumulatively: 12,307
- Nominal-condition reservoir capacity: 7,500
- Online SAC updates completed: 3
- Effective actor, critic, and entropy learning rate: 0.00003

## Final deterministic evaluation

Source runs:

- `commissioning_20261015_215633`
- `commissioning_20261015_215659`
- `commissioning_20261015_215734`

Aggregate results across three runs:

- Success rate: 3/3
- Firmware or software safety terminations: 0
- Mean first entry into ±10° upright: 0.829 s
- Mean total time within ±10° upright: 9.188 s
- Mean longest continuous time within ±10° upright: 9.188 s
- Mean upright pendulum-angle RMSE: 4.569°
- Mean absolute maximum arm angle: 67.764°
- Mean upright arm position: +11.516°
- Mean final arm position: +10.811°
- Mean PWM saturation rate: 40.147%
- Requested-to-next-applied PWM alignment: 100%

## Acceptance decision

`u000003` is accepted as the final nominal-condition online checkpoint. It
completed all three deterministic evaluations, maintained continuous upright
capture, improved pendulum-angle RMSE and reduced PWM saturation relative to
`u000002`.

Positive/CCW arm centering remains a monitored limitation. One evaluation ended
at +23.555°, but all three trials remained well within the ±100° software and
±110° firmware safety bounds. Payload-condition evaluations must continue to
report signed upright mean theta, final theta, and theta-limit terminations.

## Next condition

Freeze `u000003`, define the payload mass and mounting distance, and evaluate
zero-shot deterministic payload performance before collecting any stochastic
payload-training episodes. The Nano firmware and actor observation dimensions
remain unchanged.
