# Encoder Calibration Change — Theta 2424 / Alpha 2928

## Applied values

- Theta center raw count: **2424**
- Alpha downward raw count: **2928**
- Alpha upright raw count: **880** (inferred as 2928 minus 2048 counts)
- Theta and alpha direction signs: unchanged

These values supersede theta 2818, alpha-down 2904, and alpha-upright 854 in the active deployment configurations and current Nano firmware.

## Scope

- Updated all deployment configuration JSON files under 01_RPi_Implementations that contain encoder calibration fields.
- Updated the current universal-guard Nano firmware.
- Did not modify actor checkpoints, neural-network weights, controller runtime mathematics, direction signs, or historical hardware/simulation logs.
- Pre-change files are stored in 10_Calibration_Backups/2026-11-12_pre_theta2424_alpha2928.

## Verification before powered operation

1. Upload the updated Nano firmware.
2. Transfer the updated configurations to the Raspberry Pi.
3. Keep motor power off and run monitor mode.
4. Verify theta is approximately 0 degrees at physical arm center.
5. Verify alpha is approximately ±180 degrees hanging down.
6. Verify alpha is approximately 0 degrees upright.
7. If the physically measured upright raw count is not approximately 880, stop and replace the inferred value before powered commissioning.
8. Restart commissioning at Stage 1.

