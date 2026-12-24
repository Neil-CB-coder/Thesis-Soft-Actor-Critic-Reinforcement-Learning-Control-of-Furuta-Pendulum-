# V13 Unweighted Hardware Recalibration

This package collects new unweighted Furuta hardware data before V13 training. It uses the current policy-neutral Nano firmware; do not upload any historical calibration firmware.

## Fixed calibration and safety settings

- theta center raw count: 2424
- alpha down raw count: 2928
- alpha upright raw count: 880 (inferred half-turn)
- software theta cutoff: ±30 degrees
- maximum identification pulse: ±100 PWM
- Nano firmware: FURUTA_SAC_UNIVERSAL_GUARD_V1
- motor watchdog remains active

The Nano still has its independent ±170-degree hard cutoff. The collector imposes the much tighter ±30-degree cutoff required by identification trials.

## Install on the Raspberry Pi

```bash
cd ~/raspberry_pi_5_v13_calibration
python3 -m venv .venv
.venv/bin/pip install -r requirements-rpi5.txt
.venv/bin/python v13_calibration.py self-test
```

## Mandatory motor-off checks

```bash
cd ~/raspberry_pi_5_v13_calibration
.venv/bin/python v13_calibration.py monitor --duration 5
```

Confirm approximately 0 degrees theta at physical center, approximately ±180 degrees alpha hanging down, and approximately 0 degrees alpha upright.

## Collection order

Run every command separately. Realign theta, let the pendulum settle, and confirm a clear arm path before each powered trial.

### 1. Stationary noise — three repeats

```bash
.venv/bin/python v13_calibration.py record --profile stationary
```

### 2. Passive pendulum decay — three repeats per side

Motor power must remain OFF. Displace the pendulum approximately 30 degrees from down, hold it as directed, then release.

```bash
.venv/bin/python v13_calibration.py record --profile passive_side_a
.venv/bin/python v13_calibration.py record --profile passive_side_b
```

### 3. Actuator sweep — two repeats per profile

```bash
.venv/bin/python v13_calibration.py record --profile p60
.venv/bin/python v13_calibration.py record --profile n60
.venv/bin/python v13_calibration.py record --profile p80
.venv/bin/python v13_calibration.py record --profile n80
.venv/bin/python v13_calibration.py record --profile p100
.venv/bin/python v13_calibration.py record --profile n100
```

### 4. Delay sweep — one complete set initially

```bash
.venv/bin/python v13_calibration.py record --profile delay_short
.venv/bin/python v13_calibration.py record --profile delay_reference
.venv/bin/python v13_calibration.py record --profile delay_long
```

### 5. Held-out validation — only after the model is fitted and frozen

Do not run this profile during model development. Do not use its data for fitting.

```bash
.venv/bin/python v13_calibration.py record --profile validation
```

## Output

Every attempt receives a separate timestamped folder under `calibration_logs`. Each folder contains:

- `trial.csv`: raw counts, calibrated states, velocities, requested/applied PWM, sequence and fault state
- `metadata.json`: profile definition, calibration, hashes, termination reason and completeness flag

Incomplete or stopped runs are preserved but must not be used as completed identification trials.

## Emergency behavior

During a powered run, pressing Enter requests an immediate STOP. The program also stops on:

- ±30-degree software theta limit
- stale serial telemetry
- any Nano fault
- profile duration completion

The terminal must retain keyboard focus during powered trials.
