# V8 Delay-Aware Unweighted 400k — Raspberry Pi Deployment Candidate

This folder contains the Raspberry Pi deployment candidate exported from the
400,000-step delay-aware, no-payload V8 simulation checkpoint.

## Status

**Simulation-verified; not hardware-commissioned.** This package is archived
separately from `V8_Offline`, which remains the original hardware-tested V8
260,000-step implementation. Do not describe this candidate as a validated V8
replacement until it passes the staged hardware procedure.

The policy is still one SAC actor for swing-up and stabilization. It is not a
hybrid controller and it does not add an action-slew balancing policy.

## What differs from original V8

- seven actor inputs instead of five;
- two pending normalized commands are appended to the observation;
- the simulated command pipeline is two control steps (20 ms at 100 Hz);
- the checkpoint is step 400,000;
- the policy was trained and evaluated without the payload.

The matching simulation checkpoint and evaluation evidence are archived at:

`03_Simulation_Training/V8_Delay_Aware_Unweighted_400k`

## Safety envelope

- staged Pi software stops: 30, 60, 110, then 155 degrees;
- full-run guard warning: 130 degrees;
- Nano hard cutoff expected by the configs: 170 degrees;
- emergency Enter stop, stale-serial stop, and verified PWM-zero/disarm behavior
  are retained from the V11 delay-aware runtime on which this candidate runtime
  was based.

The currently archived universal Nano firmware is shared separately under
`02_Nano_Firmware_Current`; it is not duplicated here.

## Contents

- `raspberry_pi_5_v8_delay_aware/rpi5_controller_v8_delay_aware.py`
- `raspberry_pi_5_v8_delay_aware/actor_v8_delay_aware_step400000.npz`
- `raspberry_pi_5_v8_delay_aware/actor_v8_delay_aware_step400000.json`
- four staged commissioning configs;
- `export_actor_numpy_v8da.py`, retained for traceability;
- `test_v8da_deployment.py`, a self-contained desktop verification test.

## Required commissioning order

1. Compare the Nano firmware ID and its 170-degree cutoff with the current
   archived firmware.
2. With the motor PSU disconnected, run self-test, monitor, and safety-test.
3. Reconnect the PSU only after the unpowered checks pass.
4. Run Stage 1 first, then review its CSV before increasing the envelope.
5. Keep the terminal focused; pressing Enter requests a verified emergency stop.

Example unpowered check after transfer:

```bash
cd ~/raspberry_pi_5_v8_delay_aware
python3 -m venv .venv
.venv/bin/pip install -r requirements-rpi5.txt
.venv/bin/python rpi5_controller_v8_delay_aware.py --config config_v8da_stage1_100pwm_30deg_2s.json --mode self-test
```

The powered confirmation phrase is `RUN V8DA COMMISSIONING`.
