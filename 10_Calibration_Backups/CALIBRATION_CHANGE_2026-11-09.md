# Encoder Calibration Change — 2026-11-09

## Applied calibration

- Theta center raw count: **2832 -> 3427**
- Theta direction: **-1** (unchanged)
- Alpha upright raw count: **876** (unchanged and physically verified)
- Alpha down reference: **2924** (unchanged; exactly 2048 counts from upright)
- Alpha direction/sign fields: **unchanged**
- Actor/checkpoint files: **unchanged**

The observed alpha-down value of 2905 was not adopted because the physically
verified upright value remained 876. A down reference of 2924 is exactly 180
degrees (2048 counts) from that upright reference.

## Files updated

- Current universal-guard Arduino Nano firmware
- 30 deployable `config*.json` files under `01_RPi_Implementations`, covering
  V8, V8 online learning, V8 delay-aware, universal switching, and V11

Historical hardware logs, simulation artifacts, and actor network files were
not modified.

## Backup

The pre-change firmware and all 30 pre-change deployment configurations are in:

`10_Calibration_Backups/2026-11-09_pre_theta3427/`

## Required validation before motor power

1. Upload the updated universal-guard firmware to the Nano.
2. Transfer the intended updated deployment package/configuration to the RPi.
3. Run self-test and a five-second motor-disabled monitor test.
4. Confirm theta is approximately 0 degrees at mechanical center.
5. Confirm alpha is approximately 0 degrees upright and approximately 180
   degrees downward.
6. Run the motor-off safety test before staged powered commissioning.
