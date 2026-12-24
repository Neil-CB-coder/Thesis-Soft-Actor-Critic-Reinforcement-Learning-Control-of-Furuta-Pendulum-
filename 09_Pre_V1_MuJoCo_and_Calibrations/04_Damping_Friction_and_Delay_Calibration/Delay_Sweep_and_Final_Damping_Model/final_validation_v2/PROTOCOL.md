# Frozen final validation V2

This is the independent validation of the spring-friction coupled model developed after V1 failed. The XML, companion dead-zone map, parameters, simulator code, input, and thresholds are hashed before collection. Do not refit using this trial.

## Unseen input

- +90 PWM from 0.75 to 0.90 seconds
- -75 PWM from 1.75 to 1.95 seconds
- +70 PWM from 2.75 to 2.90 seconds
- six-second recording at approximately 100 Hz
- firmware stop at absolute theta of 30 degrees

The exact amplitudes and three-pulse sequence were not used in model fitting. The frozen prediction keeps theta between 0 and approximately +9.48 degrees.

## Pass thresholds fixed before collection

| Metric | Maximum |
|---|---:|
| theta RMSE | 2.0 deg |
| alpha RMSE | 3.0 deg |
| theta velocity RMSE | 12.0 deg/s |
| alpha velocity RMSE | 25.0 deg/s |
| final theta-shift error | 2.0 deg |

All checks must pass. A failed trial remains a failure and cannot be refitted and relabeled as validation.

## Procedure

1. Keep the PSU off and upload `firmware/firmware.ino` to the Arduino Nano.
2. Close Serial Monitor and any program using COM4.
3. Return theta near zero and let alpha hang downward with both joints free.
4. Switch the PSU on and clear the full arm path.
5. Run `python final_validation_v2.py collect` and type `RUN` when prompted.
6. Switch the PSU off when the six-second test completes.
