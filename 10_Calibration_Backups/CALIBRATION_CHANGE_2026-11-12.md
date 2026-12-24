# Encoder Calibration Change — 2026-11-12

## Applied calibration values

- Theta center raw count: **2818**
- Alpha downward raw count: **2904**
- Alpha upright raw count: **854**
- Theta and alpha direction signs: unchanged

These values supersede theta 3427, alpha-down 2924, and alpha-upright 876 in the active deployment configurations and current Nano firmware.

The final alpha endpoints differ by 2050 counts (approximately 180.18 degrees at 4096 counts per revolution). The 2-count offset from an exact half-turn is about 0.176 degrees. The controller runtime conversion remains unchanged; only its calibration self-test permits a 0.5-degree endpoint tolerance.

## Scope

- Updated all deployment config JSON files under 01_RPi_Implementations that contain encoder calibration fields.
- Updated the current universal-guard Nano firmware under 02_Nano_Firmware_Current.
- Did **not** modify actor checkpoints, policy weights, controller mathematics, direction signs, or historical hardware/simulation logs.
- Pre-change copies are stored in 10_Calibration_Backups/2026-11-12_pre_theta2806_alpha2902.

## Required checks before powered operation

1. Upload the updated Nano firmware.
2. Transfer the updated controller configuration(s) to the Raspberry Pi.
3. Keep the motor power supply off and run monitor mode.
4. At physical arm center, confirm theta is approximately 0 degrees.
5. With the pendulum hanging down, confirm alpha is approximately ±180 degrees.
6. At physical upright, confirm alpha is approximately 0 degrees.
7. Rotate both joints slowly through their normal range and verify smooth wrapping with no discontinuities other than the expected 4095-to-0 raw-count wrap.
8. Begin again at the lowest commissioning envelope before using full PWM.

