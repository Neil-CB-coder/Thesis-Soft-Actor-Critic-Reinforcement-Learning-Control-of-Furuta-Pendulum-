# Raspberry Pi 5 V9 commissioning

This directory runs the V9 single-SAC actor at 100 Hz. NumPy performs inference;
PyTorch and MuJoCo are not needed on the Raspberry Pi.

## Copy from Windows CMD

Run this from Windows CMD on the PC:

```cmd
scp -r "C:\Users\Neil Christian\Documents\Codex\2026-09-03\i-w\HARDWARE_DEPLOYMENT_V9\raspberry_pi_5_v9" neil@furuta-pi.local:/home/neil/
```

This creates `/home/neil/raspberry_pi_5_v9` and leaves the V8 directory intact.

## Prepare and test on the Pi

```bash
cd ~/raspberry_pi_5_v9
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-rpi5.txt
.venv/bin/python rpi5_controller_v9.py --mode self-test
```

The self-test should report checkpoint step `180000`,
`single_sac_no_runtime_hybrid`, and `PASS`.

With the Nano connected and the motor PSU disconnected, confirm communication:

```bash
.venv/bin/python rpi5_controller_v9.py --mode monitor --duration 5
```

It must receive about 500 samples, show `PWM=0 fault=NONE`, and save a monitor
log. Then run the motor-off safety test:

```bash
.venv/bin/python rpi5_controller_v9.py --mode safety-test
```

This confirms the 60 ms Nano watchdog and the independent 110-degree cutoff.
The Nano should identify itself as `V8_SAC_HW_ENVELOPE_V2`; the firmware name
does not need to change for the V9 actor.

## Staged powered commissioning

For each powered run, start with theta near zero and alpha hanging downward.
Press Enter in the focused terminal at any time to send STOP and disarm the Nano.
The exact arming phrase is `RUN V9 COMMISSIONING`.

Stage 1 is 2 seconds, full PWM, and an 80-degree host cutoff:

```bash
.venv/bin/python rpi5_controller_v9.py \
  --config config_hardware_rpi5_v9.json \
  --mode policy
```

After inspecting the saved CSV and confirming normal swing-up/capture behavior,
stage 2 is 4 seconds with the trained 100-degree workspace:

```bash
.venv/bin/python rpi5_controller_v9.py \
  --config config_v9_stage2_255pwm_100deg_4s.json \
  --mode policy
```

Stage 3 is the full 10-second validation:

```bash
.venv/bin/python rpi5_controller_v9.py \
  --config config_v9_stage3_255pwm_100deg_10s.json \
  --mode policy
```

Commissioning remains time bounded in this package. A continuous mode should be
enabled only after the V9 hardware logs confirm stable operation; the Enter STOP,
100-degree host cutoff, serial stale timeout, and Nano safeguards remain required.
