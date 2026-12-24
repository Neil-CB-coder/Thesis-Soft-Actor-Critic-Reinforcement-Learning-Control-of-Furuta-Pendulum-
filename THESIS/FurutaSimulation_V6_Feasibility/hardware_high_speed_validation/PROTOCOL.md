# High-speed model check

This diagnostic tests the range where the frozen model is currently being
extrapolated. It does not overwrite or refit the validated V2 artifacts.

## Safety controls

- firmware refuses a run unless theta begins within 5 degrees of zero;
- firmware removes PWM at 25 degrees of theta;
- every powered pulse lasts only 0.08 to 0.12 seconds;
- firmware removes PWM after four seconds even if the computer disconnects;
- the collector performs a motor-off rest and encoder check before every run;
- each direction and amplitude is a separate run that requires typing `RUN`.

## Predicted profiles

| Order | Profile | Pulse | Predicted max theta | Predicted theta speed |
|---:|---|---:|---:|---:|
| 1 | P120 | +120 PWM, 0.12 s | 13.50 deg | 87.08 deg/s |
| 2 | N120 | -120 PWM, 0.12 s | 13.77 deg | 88.77 deg/s |
| 3 | P160 | +160 PWM, 0.10 s | 17.87 deg | 124.45 deg/s |
| 4 | N140 | -140 PWM, 0.10 s | safer replacement chosen after P160 reached 23.20 deg | to measure |

The original N160, P200, and N200 profiles are suspended because P160 left
only 1.80 degrees of margin below the theta cutoff.

The predictions are exactly what this test is intended to challenge. Stop the
sequence if any run reaches the 25-degree cutoff, produces unexpected motion,
or fails the rest check. Do not continue to the next amplitude after a safety
stop.

## Procedure

1. Keep the PSU off and upload `firmware/firmware.ino` to the Arduino Nano.
2. Close Arduino Serial Monitor and any program using the configured COM port.
3. Return theta near zero and let alpha hang down with both joints free.
4. Clear the complete arm and pendulum path, then switch on the PSU.
5. Run `python collect_high_speed.py P120` and type `RUN` when prompted.
6. Switch off the PSU and inspect the saved summary before resetting the arm.
7. Repeat in the table order only after the preceding run completed normally.
8. After at least one positive and one negative run, execute
   `python analyze_high_speed.py`. All six trials are preferred.

The existing calibration is retained: theta zero count 2832, theta direction
-1, alpha down count 2924 (equivalent to upright zero count 876), and clockwise
alpha-positive convention.
