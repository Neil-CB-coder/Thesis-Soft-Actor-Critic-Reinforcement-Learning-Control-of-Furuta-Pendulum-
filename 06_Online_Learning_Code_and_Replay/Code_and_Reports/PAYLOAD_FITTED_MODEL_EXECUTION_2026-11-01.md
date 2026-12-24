# V8 payload-aware model execution — 2026-11-01

## Outcome

The measured 50 g payload at 250 mm was added to the V8 MuJoCo model and the
remaining actuator/damping parameters were identified from hardware episodes
46–55. The corrected model reproduces the observed hardware failure, but none
of the bounded 5,000-update adaptation ladders produced a promotable actor.
Accepted hardware actor `u000005` remains unchanged and deployed candidates
from these experiments are prohibited.

## Identification

- Fixed measured rigid-body values: combined mass 0.070 kg, COM 0.220571 m,
  hinge inertia 0.00370124 kg m².
- Fit episodes: seeds 46, 47, 49, 50, 51, 53, 54.
- Held-out episodes: seeds 48, 52, 55.
- Identified command delay: 20 ms.
- Identified multipliers relative to hardware-supported V3:
  - positive gear: 2.328161
  - negative gear: 2.156720
  - theta damping: 1.522897
  - alpha damping: 0.486443
- Held-out normalized endpoint score: 2.15476 → 0.69318, a 67.83% reduction.
- Arm stiffness and Coulomb friction were held fixed after a six-parameter fit
  drove both to their bounds.

## Closed-loop reproduction gate

Unchanged accepted `u000005`, 20 deterministic downward episodes:

- Simple point-mass payload model: 20/20 swing-ups, 0% theta-limit activation.
- Hardware-fitted payload model: 0/20 swing-ups, 100% theta-limit activation.
- Hardware-fitted closest approach: 73.12° mean, 65.99° best.

The simple model was rejected for training. The fitted model passed the
failure-reproduction gate.

## Adaptation ladders

1. Direct SAC at 0.1× learning rate was stopped after nominal deterministic
   success collapsed from 100% to 0% by update 1,000.
2. Critic warm-up plus low-rate anchored SAC preserved nominal success at 100%
   through update 5,000, but payload success remained 0%.
3. Critic warm-up plus stronger anchored SAC also preserved nominal success at
   100%, but payload success remained 0%.
4. The same anchored schedule with a simulation-only ±170° soft training limit
   and a strict ±100° evaluation limit preserved nominal success at 100%, but
   payload success remained 0%.

## Promotion decision

No generated checkpoint passes the payload promotion gate. Keep
`v8_online_payload_50g_r250mm_u000005.pt` as the accepted actor. The next valid
experiment is a longer payload curriculum (tens of thousands of environment
steps) using the fitted model and periodic strict ±100° payload plus nominal
evaluation. Do not deploy any checkpoint from the three 5k artifact folders.
