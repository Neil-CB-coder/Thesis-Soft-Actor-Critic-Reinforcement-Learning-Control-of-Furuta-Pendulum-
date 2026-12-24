# V17 staged hardware deployment

V17 is a five-state, single-SAC, unweighted policy. It was warm-started from V16 and retrained on a model corrected by replaying the failed V16 hardware trace. The selected checkpoint is step 50,000.

## Selection evidence

- 100 nominal downward-start trials: 100% swing-up, 3.67 s mean balance, 5% theta-limit termination.
- 50 fully randomized downward-start trials: 100% swing-up, 0.85 s mean balance, 20% theta-limit termination.
- The corrected model reproduced the V16 hardware failure at 1.75 s versus 1.56 s measured.
- Hardware status: staged validation pending. Do not jump directly to full PWM.

## Embedded calibration and safety

- theta zero: 2424 counts
- alpha down: 2928 counts
- alpha upright: 854 counts
- theta direction: -1
- policy alpha sign: +1
- theta-guard warnings: 25° / 50° / 100° / 130°
- full software limit: 155°
- independent Nano cutoff: 170°
- firmware: unchanged universal guard

## Git Bash upload

```bash
scp -r "/c/Users/Neil Christian/Documents/Codex/2026-09-03/i-w/HARDWARE_DEPLOYMENT_V17/raspberry_pi_5_v17" neil@furuta-pi.local:~/
```

Upload the Nano firmware only if the current universal-guard sketch is not already installed.

## Pi setup and verification

```bash
cd ~/raspberry_pi_5_v17
python3 -m venv .venv
.venv/bin/pip install -r requirements-rpi5.txt

.venv/bin/python rpi5_controller_v17.py \
  --config config_v17_stage1_100pwm_30deg_2s.json \
  --mode self-test

.venv/bin/python rpi5_controller_v17.py \
  --config config_v17_stage1_100pwm_30deg_2s.json \
  --mode monitor \
  --duration 5
```

Do not proceed if telemetry is absent, either encoder is unstable, theta is not near 0°, alpha is not near the down pose, or any fault appears.

## Mandatory staged policy tests

Stage 1:

```bash
.venv/bin/python rpi5_controller_v17.py \
  --config config_v17_stage1_100pwm_30deg_2s.json \
  --mode policy
```

Stage 2, only after Stage 1 behaves normally:

```bash
.venv/bin/python rpi5_controller_v17.py \
  --config config_v17_stage2_150pwm_60deg_3s.json \
  --mode policy
```

Stage 3, only after Stage 2 behaves normally:

```bash
.venv/bin/python rpi5_controller_v17.py \
  --config config_v17_stage3_200pwm_110deg_4s.json \
  --mode policy
```

Full stage, only after Stages 1–3 pass:

```bash
.venv/bin/python rpi5_controller_v17.py \
  --config config_v17_full_255pwm_155deg_10s.json \
  --mode policy
```

Type `RUN V17 COMMISSIONING` to arm. Press Enter during a run for the host emergency stop. Each policy run saves a CSV and JSON record under `hardware_logs/`.

