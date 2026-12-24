# V8 online Raspberry Pi runtime

This runtime is separate from `rpi5_controller_v8.py`. The Nano firmware and
serial protocol remain unchanged.

## Modes

- `--episode-type evaluation`: deterministic mean action. Metadata marks the log
  as excluded from training replay.
- `--episode-type training`: stochastic action sampled from the SAC actor's
  learned mean and standard-deviation heads. It requires an explicit
  `--exploration-seed`.

Both modes retain the software theta bound, Nano theta bound, serial watchdog,
encoder fault handling, and terminal Enter emergency stop. Training mode does
not bypass or weaken any safety action.

## Motor-off verification

```bash
cd ~/raspberry_pi_5
.venv/bin/python rpi5_controller_v8_online.py \
  --config config_online_nominal_255pwm_100deg.json \
  --mode self-test
```

```bash
.venv/bin/python rpi5_controller_v8_online.py \
  --config config_online_nominal_255pwm_100deg.json \
  --mode monitor \
  --duration 5
```

## Deterministic nominal evaluation

```bash
.venv/bin/python rpi5_controller_v8_online.py \
  --config config_online_nominal_255pwm_100deg.json \
  --mode policy \
  --episode-type evaluation \
  --condition nominal_no_payload \
  --duration 10
```

The arming phrase is `RUN V8 EVALUATION`.

## Stochastic nominal collection

Run this only after motor-off verification and the deterministic evaluation gate
pass:

```bash
.venv/bin/python rpi5_controller_v8_online.py \
  --config config_online_nominal_255pwm_100deg.json \
  --mode policy \
  --episode-type training \
  --condition nominal_no_payload \
  --exploration-seed 2026101201 \
  --duration 10
```

Use a unique recorded seed for every training episode. The arming phrase is
`RUN V8 ONLINE TRAINING`.

Each commissioning CSV has a companion JSON containing episode type, replay
eligibility, condition, exploration seed, actor hash, update count, termination
reason, and whether the exact terminal observation was logged.

## Enter-confirmed training batch

Batch mode runs the same guarded policy path repeatedly and saves a separate
commissioning CSV/JSON pair for every seed. It never starts the next episode
automatically. After each verified STOP, manually realign the apparatus and
press Enter to start the next episode. Type `Q` and press Enter while idle to
end the batch. During motion, Enter remains the emergency stop.

```bash
cd ~/raspberry_pi_5
.venv/bin/python rpi5_controller_v8_online.py \
  --config config_online_payload_50g_r250mm_u000005_255pwm_100deg.json \
  --mode batch-training \
  --condition payload_50g_r250mm \
  --start-seed 11 \
  --episodes 5 \
  --duration 2
```

Use `--episodes 0` only when an open-ended batch is specifically desired. The
loop still waits for a fresh Enter before every episode. A batch manifest named
`hardware_logs/online_batch_<timestamp>.json` is updated after every verified
episode, so completed runs remain recorded if the batch is interrupted.

If the alignment preflight fails, the motor remains disarmed and the batch
returns to the waiting prompt. Realign the apparatus and press Enter again; the
same seed is retained because the rejected attempt never armed the motor. A
failure to verify `armed=0` and `PWM=0`, or a serial/firmware communication
error, ends the batch instead of attempting another episode.
