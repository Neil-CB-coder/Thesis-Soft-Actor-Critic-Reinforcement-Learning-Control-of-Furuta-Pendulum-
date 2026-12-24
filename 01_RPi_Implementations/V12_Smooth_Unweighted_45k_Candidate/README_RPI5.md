# V12 Smooth Unweighted — RPi 5 Candidate

This package deploys the selected V12-A projected-SAC checkpoint at step 45,000.
It remains a single five-state SAC actor for swing-up and stabilization and does
not use a runtime policy switch, action filter, or secondary balance controller.

## Calibration and firmware

- Nano firmware: `FURUTA_SAC_UNIVERSAL_GUARD_V1`
- Theta center raw count: `3427`
- Theta direction: `-1`
- Alpha upright raw count: `876`
- Alpha down raw count: `2924`
- Nano hard theta cutoff: `170 degrees`

## Required order

Keep the motor PSU disconnected for self-test, monitor, and safety-test. After
those pass, commission Stage 1 before Stage 2, Stage 3, and the full envelope.

```bash
.venv/bin/python rpi5_controller_v12.py --config config_v12_stage1_100pwm_30deg_2s.json --mode self-test
.venv/bin/python rpi5_controller_v12.py --config config_v12_stage1_100pwm_30deg_2s.json --mode monitor --duration 5
.venv/bin/python rpi5_controller_v12.py --config config_v12_stage1_100pwm_30deg_2s.json --mode safety-test
```

Only proceed to powered policy tests after the above checks pass.
