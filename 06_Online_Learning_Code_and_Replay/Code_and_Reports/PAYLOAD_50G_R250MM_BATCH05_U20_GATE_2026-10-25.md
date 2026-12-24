# Payload 50 g at 250 mm: batch 05 and u20 hardware gate

## Batch 05

The five stochastic hardware episodes used exploration seeds 21 through 25 and the accepted V8 u000005 actor. All five episodes passed preflight, ended at the software theta limit, and verified a disarmed Nano at PWM 0 with no firmware fault.

| Seed | Duration (s) | Closest upright error (deg) | Theta range (deg) | Samples within 20 deg upright | PWM sign reversals |
|---:|---:|---:|---:|---:|---:|
| 21 | 1.072 | 73.74 | -68.47 to +100.99 | 0 | 8 |
| 22 | 1.012 | 73.48 | -69.79 to +100.20 | 0 | 8 |
| 23 | 1.553 | 13.54 | -100.28 to +84.55 | 12 | 17 |
| 24 | 1.583 | 12.92 | -102.57 to +92.46 | 13 | 9 |
| 25 | 1.052 | 71.37 | -69.43 to +100.63 | 0 | 4 |

Batch 05 contributed 621 validated transitions. Together, batches 04 and 05 added 35 near-upright samples. Seeds 23 and 24 provided the strongest new swing-up evidence.

## Replay and critic recalibration

The expanded replay contains 90,000 retained simulation transitions, 7,500 nominal hardware transitions, and 3,211 payload hardware transitions. The payload priority pool contains 125 transitions ending within 20 degrees upright.

The actor stayed frozen while the critics were recalibrated. Mean twin TD MSE on one identical stratified 256-transition batch was:

| Critic-only updates | Mean twin TD MSE |
|---:|---:|
| 0 | 24,724.061 |
| 25 | 23,988.006 |
| 50 | 23,352.437 |
| 75 | 22,973.992 |
| 100 | 22,715.188 |

Critic-100 was selected as the starting point for bounded actor updates.

## Candidate screen

Candidates u10, u15, u20, u25, and u30 were screened against 7,500 retained nominal states, the five strongest recorded payload trajectories, and retained hardware guard-region states. The screen does not simulate the plant and does not establish hardware success.

u20 was selected for the next deterministic hardware gate. Its nominal deterministic-action drift MAE is 0.006683, below the 0.05 cap. Its mean guard-centering command improved by 0.008446 and its near-upright guard-centering command improved by 0.008947 relative to accepted u000005.

## Exported gate package

- Actor: `rpi_runtime/actor_v8_online_payload_50g_r250mm_batch05_u000020.npz`
- Config: `rpi_runtime/config_online_payload_50g_r250mm_batch05_u000020_255pwm_100deg.json`
- Actor SHA-256: `B140D3DC8B4E10B768D5A7595527B61AC1DE4537D89C987FFA2A8BEE7EB2F617`
- Source checkpoint SHA-256: `4FB7A3B86A60A60E345BB6A6EDD50D1693F66804EE1EA7A5710F251666CD5EFC`

The local Raspberry Pi controller self-test passed. Hardware promotion still requires motor-off monitor verification followed by a deterministic two-second payload evaluation under the existing safety envelope.

## Deterministic hardware gate result

The u20 deterministic hardware gate was **rejected**. The episode ran for 1.042 s before the software theta limit, traveled from -61.00 to +100.28 degrees theta, and came no closer than 72.77 degrees from upright. It recorded no samples within 20 degrees upright and only two policy-action sign reversals.

The accepted u000005 deterministic payload baseline also terminated at the software theta limit, but came slightly closer to upright at 68.29 degrees. Therefore, u20 did not improve deterministic payload swing-up and must not replace u000005.

This result also shows the limitation of the offline centering screen: u20 produced better center-directed actions on retained guard-region states, but the deterministic trajectory did not reach those useful near-upright states. The strong stochastic seeds 23 and 24 reached roughly 13 degrees from upright because their exploration sequences generated more action reversals. The next update must improve deterministic swing-up reachability, not only guard-region centering.
