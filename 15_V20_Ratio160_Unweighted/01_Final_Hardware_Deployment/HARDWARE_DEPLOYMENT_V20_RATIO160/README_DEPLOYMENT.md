# V20 Ratio-1.60 Experimental Deployment

This package deploys the best hard-seed candidate observed during the V20
delay-centered search. It remains one deterministic SAC actor; there is no
runtime policy switch, PD controller, or hybrid capture controller.

Simulation status: 100% downward swing-up, zero capture losses, zero theta
guard activations, 7.168 s mean balance time within +/-30 degrees theta, and
9.836 PWM near-upright delta RMS on the hard seed set. This candidate is
experimental and has not passed the final 8.0 s / 8 PWM qualification gate.

The actor has six inputs. The first five are the V18 encoder-derived state and
the sixth is the normalized motor command pending through the measured
one-control-step delay. The Raspberry Pi controller supplies this sixth value.

The Nano universal-guard firmware is unchanged. Current calibration and safety
settings are theta zero 2424, alpha down 2928, alpha upright 854, theta warning
at 130 degrees, software stop at 155 degrees, and firmware stop at 170 degrees.

## Upload from Git Bash

```bash
cd "/c/Users/Neil Christian/Documents/Codex/2026-09-03/i-w/HARDWARE_DEPLOYMENT_V20_RATIO160"
scp -r raspberry_pi_5_v20_ratio160 neil@furuta-pi.local:/home/neil/
```

## Raspberry Pi checks and 255-PWM run

```bash
cd ~/raspberry_pi_5_v20_ratio160

~/raspberry_pi_5/.venv/bin/python rpi5_controller_v20_ratio160.py \
  --config config_v20_full_255pwm_155deg_10s.json \
  --mode self-test

~/raspberry_pi_5/.venv/bin/python rpi5_controller_v20_ratio160.py \
  --config config_v20_full_255pwm_155deg_10s.json \
  --mode monitor \
  --duration 5

~/raspberry_pi_5/.venv/bin/python rpi5_controller_v20_ratio160.py \
  --config config_v20_full_255pwm_155deg_10s.json \
  --mode policy \
  --duration 4
```

At the arming prompt, type `RUN V20 COMMISSIONING`. Keep the terminal focused;
press Enter for the emergency stop.

## Retrieve the latest CSV and JSON with one password entry

```bash
DEST="/c/Users/Neil Christian/Documents/Codex/2026-09-03/i-w/HARDWARE_DEPLOYMENT_V20_RATIO160/hardware_logs"
mkdir -p "$DEST"
ssh neil@furuta-pi.local 'cd /home/neil/raspberry_pi_5_v20_ratio160/hardware_logs && f=$(ls -1t commissioning_*.csv | head -n 1) && b=${f%.csv} && tar -cf - "$b.csv" "$b.json"' | tar -xf - -C "$DEST"
```
