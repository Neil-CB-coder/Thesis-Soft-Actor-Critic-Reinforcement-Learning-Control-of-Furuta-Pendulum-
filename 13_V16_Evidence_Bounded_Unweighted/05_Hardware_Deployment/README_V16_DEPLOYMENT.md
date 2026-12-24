# V16 staged hardware deployment

V16 is a five-state, single-SAC, unweighted candidate initialized from V8. The selected checkpoint is step 30,000. It is simulation-selected and hardware-validation pending.

## Calibration embedded in this package

- theta zero: 2424 counts
- alpha down: 2928 counts
- measured alpha upright reference: 854 counts
- theta direction: -1
- policy alpha sign: +1
- theta-guard warning: 25° / 50° / 100° / 130° for Stages 1 / 2 / 3 / full
- full software limit: 155°
- independent Nano cutoff: 170°

The measured alpha references are approximately 182.3° apart. The controller accepts this as an independently measured reference pair within a 5° setup tolerance; it does not silently rewrite either count.

## Git Bash upload from Windows

```bash
scp -r "/c/Users/Neil Christian/Documents/Codex/2026-09-03/i-w/HARDWARE_DEPLOYMENT_V16/raspberry_pi_5_v16" neil@furuta-pi.local:~/
```

`scp` will prompt for the Raspberry Pi password unless SSH keys are configured.

Upload the Nano sketch separately through Arduino IDE:

`nano_firmware_universal/firmware_furuta_sac_universal_guard/firmware_furuta_sac_universal_guard.ino`

## Raspberry Pi setup and verification

```bash
cd ~/raspberry_pi_5_v16
python3 -m venv .venv
.venv/bin/pip install -r requirements-rpi5.txt

.venv/bin/python rpi5_controller_v16.py \
  --config config_v16_stage1_100pwm_30deg_2s.json \
  --mode self-test

.venv/bin/python rpi5_controller_v16.py \
  --config config_v16_stage1_100pwm_30deg_2s.json \
  --mode monitor \
  --duration 5
```

Do not proceed if self-test fails, telemetry is absent, theta is not near 0°, alpha is not near the down pose, an encoder fault appears, or the raw zero reference has shifted.

## Staged policy commands

Stage 1:

```bash
.venv/bin/python rpi5_controller_v16.py \
  --config config_v16_stage1_100pwm_30deg_2s.json \
  --mode policy
```

Stage 2, only after Stage 1 behaves normally:

```bash
.venv/bin/python rpi5_controller_v16.py \
  --config config_v16_stage2_150pwm_60deg_3s.json \
  --mode policy
```

Stage 3, only after Stage 2 behaves normally:

```bash
.venv/bin/python rpi5_controller_v16.py \
  --config config_v16_stage3_200pwm_110deg_4s.json \
  --mode policy
```

Full stage, only after Stages 1–3 pass:

```bash
.venv/bin/python rpi5_controller_v16.py \
  --config config_v16_full_255pwm_155deg_10s.json \
  --mode policy
```

Type `RUN V16 COMMISSIONING` only when the mechanism is aligned and the emergency stop is ready. Press Enter during a run for the host emergency stop.

Each policy run saves a CSV and JSON record under `hardware_logs/`.

