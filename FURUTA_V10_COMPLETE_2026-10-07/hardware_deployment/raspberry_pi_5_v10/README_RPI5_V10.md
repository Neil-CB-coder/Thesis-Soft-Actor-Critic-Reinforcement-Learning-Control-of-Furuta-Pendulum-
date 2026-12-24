# Raspberry Pi 5 V10 commissioning

This directory runs the V10 step-240,000 single-SAC actor at 100 Hz using NumPy.
PyTorch and MuJoCo are not required on the Raspberry Pi.

The Nano firmware remains `V8_SAC_HW_ENVELOPE_V2`. It was not changed because
the communication protocol and independent watchdog, encoder, command, and
110-degree theta-limit protections are unchanged.

## Setup and motor-off checks

```bash
cd ~/raspberry_pi_5_v10
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-rpi5.txt
.venv/bin/python rpi5_controller_v10.py --mode self-test
.venv/bin/python rpi5_controller_v10.py --mode monitor --duration 5
.venv/bin/python rpi5_controller_v10.py --mode safety-test
```

The monitor test should receive about 500 samples, show `PWM=0 fault=NONE`, and
save a CSV. Keep the motor PSU disconnected for the monitor and safety tests.

## Staged powered commissioning

Start with theta near zero and alpha hanging downward. Press Enter in the focused
terminal at any time to send STOP and disarm the Nano. The exact arming phrase is
`RUN V10 COMMISSIONING`.

Stage 1, 2 seconds, 255 PWM cap, 80-degree host limit:

```bash
.venv/bin/python rpi5_controller_v10.py \
  --config config_hardware_rpi5_v10.json \
  --mode policy
```

Stage 2, 4 seconds, 255 PWM cap, 100-degree host limit:

```bash
.venv/bin/python rpi5_controller_v10.py \
  --config config_v10_stage2_255pwm_100deg_4s.json \
  --mode policy
```

Stage 3, 10 seconds, 255 PWM cap, 100-degree host limit:

```bash
.venv/bin/python rpi5_controller_v10.py \
  --config config_v10_stage3_255pwm_100deg_10s.json \
  --mode policy
```

Commissioning remains time bounded. Review each saved CSV before advancing.

