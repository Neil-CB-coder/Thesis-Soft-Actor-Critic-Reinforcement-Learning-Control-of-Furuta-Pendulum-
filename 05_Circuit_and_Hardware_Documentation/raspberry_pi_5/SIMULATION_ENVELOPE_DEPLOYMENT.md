# V8 simulation-envelope deployment

The selected step-260000 actor was trained with normalized PWM mapped to
`[-255, 255]`, a `+/-155 degree` theta termination, and 10-second episodes.
Its ten deterministic downward evaluations all succeeded, with mean swing-up
time 2.417 s, mean stabilization time 2.512 s, mean maximum absolute theta
84.117 degrees, and maximum observed absolute theta 87.668 degrees.

The original `V8_SAC_HW_COMMISSION_V1` firmware remains the preserved
low-energy commissioning build. The separate `V8_SAC_HW_ENVELOPE_V2` build
accepts the simulation PWM range, independently stops at `+/-110 degrees`, and
retains the 60 ms command watchdog. Every host configuration stops before the
Nano cutoff.

## Alpha convention correction after Stage 3

A powered Stage 3 comparison found that a negative-theta acceleration was
reported as negative alpha motion on the apparatus, while the saved MuJoCo
evaluation produced positive alpha motion for the same theta/action direction.
The earlier clockwise-positive hardware convention was therefore opposite to
the convention learned by the actor.

All deployment configurations now use the MuJoCo convention directly: alpha
zero is upright and counterclockwise motion is positive when viewed from the
defined front side. This is represented by `alpha_clockwise_sign: -1.0` and
`policy_alpha_sign: 1.0`. Encoder zero counts, theta direction, motor direction,
and Nano firmware are unchanged. Logs created before this correction remain
clockwise-positive and must be sign-inverted before comparison with new logs.

## Fixed ramp stages

| Stage | Host PWM limit | Host theta limit | Duration |
|---|---:|---:|---:|
| 1 | +/-100 | +/-30 deg | 1.0 s |
| 2 | +/-150 | +/-50 deg | 1.5 s |
| 3 | +/-200 | +/-75 deg | 2.5 s |
| 3B diagnostic | +/-200 | +/-100 deg | 4.0 s |
| 4 | +/-255 | +/-100 deg | 4.0 s |
| 4B capture slew | +/-255 | +/-100 deg | 4.0 s |
| Full evaluation | +/-255 | +/-100 deg | 10.0 s |

Run one stage at a time and inspect its CSV before advancing. The first four
stages are commissioning evidence; only the final 10-second run tests the same
episode duration as simulation.

Stage 3B is a diagnostic follow-up after Stage 4. It keeps the full Stage 4
travel and duration while reducing only the host PWM limit to 200. Use it to
separate excess motor authority from theta-limit effects before a full run.

Stage 4B retains the Stage 4 swing-up command. After the pendulum first enters
the +/-10 degree upright region, it limits each 10 ms action change to 0.25
(63.75 PWM before rounding). The limiter remains active until the pendulum
leaves +/-30 degrees. Ten deterministic MuJoCo evaluations retained 100 percent
swing-up and end-stability success with no theta-limit failures. The original
Stage 4 file remains unchanged for comparison and rollback.

### Stage 4B hardware disposition: rejected

The 2026-10-02 hardware run `commissioning_20261002_152615` reached upright at
0.808 s, but the angle-only capture limiter engaged while alpha velocity was
still high. The pendulum then accumulated approximately 3.65 net revolutions,
reached 1537 deg/s, and drove theta to the 100 degree software boundary at
2.19 s. STOP was acknowledged and the Nano verified disarmed at PWM zero with
no firmware fault. Do not repeat Stage 4B. The original Stage 4 configuration
remains the last successful hardware profile.

## Virtual emergency stop

During `--mode policy`, keep the Pi terminal focused. Press Enter at any time to
send `STOP`. The controller prints confirmation, sets the log termination reason
to `user_enter_stop`, and the Nano sets PWM to zero and disarms. If host commands
stop for any reason, the Nano watchdog independently stops PWM after 60 ms.

## Example stage command

```bash
.venv/bin/python rpi5_controller_v8.py \
  --config config_envelope_stage1_100pwm_30deg.json \
  --mode policy
```

The controller verifies the envelope firmware ID before preflight and refuses to
run these configurations against the earlier commissioning firmware.
