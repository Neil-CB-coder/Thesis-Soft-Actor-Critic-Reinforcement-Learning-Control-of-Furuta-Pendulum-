# Controlled Disturbance Test — Original V20 and V11

This package evaluates deterministic disturbance recovery without modifying
either SAC actor.

- V20: original approved actor, unweighted plant.
- V11: original approved actor, 50 g payload approximately 250 mm from the
  pendulum hinge.
- Nano firmware: `FURUTA_SAC_UNIVERSAL_GUARD_V1` (unchanged).

## Frozen test protocol

- Policy envelope: full ±255 PWM.
- Disturbance: five fixed-output signed pulses, either +80 or -80 PWM for the
  entire episode. The SAC policy resumes between pulses.
- Pulse duration: 0.10 s (10 samples at 100 Hz).
- Trigger: 0.50 s of continuous balance after at least 2.0 s elapsed.
- Balance gate: `|alpha| <= 10 deg` and `|alpha_dot| <= 20 deg/s`.
- Trigger bounds: `|theta| <= 120 deg`, `|theta_dot| <= 180 deg/s`.
- Pulse abort: `|alpha| >= 20 deg` or `|theta| >= 130 deg`.
- Recovery confirmation: another 0.50 s of continuous balance.
- Software theta stop: ±155 deg.
- Nano firmware cutoff: ±170 deg.
- Every later pulse requires balance and recovery to be reacquired; pulses are
  never forced while the pendulum is unstable.
- Episode duration: 25 s.
- Required dataset per condition: 10 valid +80 PWM trials and 10 valid -80
  PWM trials.

The first positive/negative pair is the hardware safety pilot. If ±80 PWM is
too violent, press Enter during an armed episode for emergency stop, or press
Ctrl+C while stopped at the next reposition prompt.

## Upload from Windows Git Bash

If an older Pi copy exists, rename it first so its logs remain recoverable:

```bash
ssh neil@furuta-pi.local 'cd /home/neil && if [ -d Disturbance_Tests_Original_V20_V11 ]; then mv Disturbance_Tests_Original_V20_V11 "Disturbance_Tests_Original_V20_V11_previous_$(date +%Y%m%d_%H%M%S)"; fi'

scp -r "/c/Users/Neil Christian/Documents/Thesis 2026/Furuta Technical Archive/01_RPi_Implementations/Disturbance_Tests_Original_V20_V11" neil@furuta-pi.local:/home/neil/
```

## One-time Raspberry Pi setup

```bash
cd ~/Disturbance_Tests_Original_V20_V11
python3 -m venv .venv
.venv/bin/python -m pip install -r raspberry_pi_5_v20_disturbance/requirements-rpi5.txt
```

## Self-tests

```bash
cd ~/Disturbance_Tests_Original_V20_V11

.venv/bin/python raspberry_pi_5_v20_disturbance/rpi5_controller_v20_disturbance.py \
  --config raspberry_pi_5_v20_disturbance/config_v20_disturbance_5x80pwm_100ms_25s.json \
  --mode self-test

.venv/bin/python raspberry_pi_5_v11_disturbance/rpi5_controller_v11_disturbance.py \
  --config raspberry_pi_5_v11_disturbance/config_v11_disturbance_5x80pwm_100ms_25s.json \
  --mode self-test
```

Both must report `"status": "PASS"`.

## Collect V20 unweighted data

Remove the payload, then run:

```bash
cd ~/Disturbance_Tests_Original_V20_V11
bash run_v20_disturbance_10.sh
```

## Collect V11 weighted data

Attach the 50 g payload at 250 mm, then run:

```bash
cd ~/Disturbance_Tests_Original_V20_V11
bash run_v11_disturbance_10.sh
```

Each script waits for Enter before every preflight so the mechanism can be
repositioned safely. A preflight failure or a run that completes fewer than all
five pulses does not count; it is retained and the same direction is retried.

The logs are automatically separated under the corresponding package's
`hardware_logs/disturbance_5x80pwm_100ms_25s_<timestamp>/` directory:

- `positive_80pwm/`
- `negative_80pwm/`
- `invalid_no_pulse/`

## Retrieve the complete datasets in Git Bash

```bash
DEST="/c/Users/Neil Christian/Documents/Thesis 2026/Furuta Technical Archive/04_Hardware_Logs/Disturbance_Tests"
mkdir -p "$DEST"

ssh neil@furuta-pi.local 'cd /home/neil/Disturbance_Tests_Original_V20_V11 && tar -czf - raspberry_pi_5_v20_disturbance/hardware_logs raspberry_pi_5_v11_disturbance/hardware_logs' | tar -xzf - -C "$DEST"
```

## Logged disturbance fields

Every CSV includes the base policy command, disturbance command, clipped
contribution, gate state, phase, trigger status, balance-loss flag, and recovery
status. Its paired JSON includes the frozen protocol and the disturbance summary
with trigger time, pre-pulse state, active samples, abort status, and recovery
time.
