# V8 online-learning dry-run report — 2026-10-12

## Starting checkpoint

- Full V8 SAC checkpoint: step 260,000, episode 285.
- Full checkpoint SHA-256:
  `E44CA951E024CCC63E1E4A70F1F8C928FC095833364E97BB2438FCD9B886294B`.
- The checkpoint contains actor, two critics, two target critics, four optimizer
  states, entropy state, RNG states, and a full 120,000-transition replay buffer.
- The immutable seed and exact V8 learning sources are stored under
  `seed_v8_step260000` with a hash manifest.

## Hardware-log reconstruction

- Input: ten nominal no-payload V8 baseline episodes from 2026-10-07.
- Output: 2,166 transitions with state shape `(2166, 5)` and action shape
  `(2166, 1)`.
- All values are finite.
- All 2,166 requested-PWM to next-sample applied-PWM checks match exactly.
- Reconstructed rewards agree with the original MuJoCo V8 reward implementation
  to a maximum absolute error of `4.44e-16` across the validation sample.
- Pendulum hinge inertia agrees exactly at `0.00057624 kg m^2`.
- Pendulum gravity-energy scale agrees exactly at `0.0288414 J`.

The legacy logger discarded the threshold-crossing sample before saving it.
Each of the ten theta-limit episodes therefore uses one explicitly labelled
conservative terminal surrogate: the final observable transition receives the
terminal flag and 750-point safety penalty. New online logs must retain the true
terminal observation.

Dataset:
`datasets/v8_nominal_baseline_20261007.npz`

Dataset SHA-256:
`3B6B50BEAEC4A487EEAD30B50004CF21B15A77A258F3A442968CD25CC59875DD`

## Stochastic actor export

- Added the SAC `log_std` head to the NumPy actor export.
- The shared deterministic arrays are bit-for-bit identical to the original V8
  deployment export.
- Downward deterministic action remains `-0.8695265055`.
- Downward learned log standard deviation is `-0.9428610802`.
- Complete stochastic actor SHA-256:
  `C498D7F9ABC7C24648013C0AA70BCE10A7E4423BD079A17FF192D08D2D8883A9`.

## Condition-aware online seed

- Retained simulation transitions: 90,000.
- Protected nominal hardware transitions: 2,166.
- Protected capacity per hardware condition: 7,500.
- Training mini-batches: 50% simulation; the remaining 50% is divided equally
  among all populated hardware-condition reservoirs.
- Online update count: zero.
- Agent parameters are unchanged from V8 step 260,000.
- Round-trip actor export is byte-identical to the stochastic seed export.

Online seed checkpoint:
`checkpoints/v8_online_seed_u000000.pt`

Online seed SHA-256:
`5B000B55903D2DB013303452C857B725B8560DDE1FC0EC432D0C85AA1663FE29`

## Update probe

One SAC update was executed in memory at 10% of the original learning rates. It
was not saved or deployed.

- Batch size: 256.
- Loss values: finite.
- Mean deterministic-action change over 256 validation states: `0.000477`.
- Maximum deterministic-action change: `0.003320`.

This verifies checkpoint restoration, mixed-condition replay sampling,
backpropagation, target updates, and optimizer restoration. It does not select a
training-update count or authorize deployment of an adapted actor.

## Next gate

Prepare a Raspberry Pi online runtime that:

1. has explicit deterministic-evaluation and stochastic-training modes;
2. records raw sampled action, post-envelope command, requested PWM, and applied
   PWM;
3. saves the threshold-crossing/fault observation before stopping;
4. writes condition, episode type, seed, actor hash, and exact termination reason
   into companion metadata;
5. retains the existing Enter emergency stop, software bound, watchdog, encoder
   fault handling, and independent Nano safety envelope.

The runtime must pass motor-off self-test and monitor checks before an armed
stochastic episode.
