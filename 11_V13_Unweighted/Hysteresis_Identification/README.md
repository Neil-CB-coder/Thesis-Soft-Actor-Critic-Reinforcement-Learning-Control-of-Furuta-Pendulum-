# V13 targeted actuator-memory identification

This package collects development data needed after the first V13 held-out validation exposed path-dependent rotary-arm behavior. These records are for model fitting. They are not validation records.

The Nano firmware and encoder calibration remain unchanged:

- firmware: `FURUTA_SAC_UNIVERSAL_GUARD_V1`
- theta zero: 2424 counts
- alpha down: 2928 counts
- alpha upright: 880 counts
- software theta cutoff: ±30 degrees
- maximum requested PWM: 90

## Required procedure

Run the monitor first. Confirm theta near 0 degrees, alpha near ±180 degrees hanging down, and `fault=NONE`.

```bash
cd ~/raspberry_pi_5_v13_hysteresis
.venv/bin/python v13_hysteresis_identification.py monitor --duration 5
```

For every powered run, center theta, let alpha settle down, clear the arm path, keep the terminal focused, and type `RUN V13 IDENTIFICATION` when prompted. Press Enter for emergency stop.

Collect two complete repeats of each profile:

```bash
.venv/bin/python v13_hysteresis_identification.py record --profile coast_pos
.venv/bin/python v13_hysteresis_identification.py record --profile coast_neg
.venv/bin/python v13_hysteresis_identification.py record --profile memory_pos
.venv/bin/python v13_hysteresis_identification.py record --profile memory_neg
.venv/bin/python v13_hysteresis_identification.py record --profile breakaway_pos
.venv/bin/python v13_hysteresis_identification.py record --profile breakaway_neg
```

Do not deploy or run `validation_v2_reserved` yet. It remains unseen until the revised model is frozen.
