# Frozen final-validation protocol

This is a single held-out validation of the accepted asymmetric coupled model. The model, parameters, input, and pass thresholds were frozen before collecting hardware data. Do not refit the model using this trial.

## New input

- -80 PWM from 0.75 to 0.95 seconds
- +80 PWM from 2.00 to 2.20 seconds
- six-second recording at approximately 100 Hz
- firmware stop at absolute theta of 30 degrees

The identification trials all used +100 followed by -100. This final input reverses the order and changes the amplitude, so it tests prediction outside the fitted input sequence. The frozen model predicts theta from -18.97 to 0 degrees and a final theta shift of -3.90 degrees.

## Pass thresholds fixed before collection

| Metric | Maximum |
|---|---:|
| theta RMSE | 2.0 deg |
| alpha RMSE | 3.0 deg |
| theta velocity RMSE | 12.0 deg/s |
| alpha velocity RMSE | 25.0 deg/s |
| final theta-shift error | 2.0 deg |

All five checks must pass. A failed check remains a validation failure; do not tune the model against this trial and relabel it as validation.

## Procedure

1. Keep the PSU off and upload `firmware/firmware.ino` to the Arduino Nano.
2. Close Arduino Serial Monitor and any program using COM4.
3. Return theta near zero and let alpha hang downward. Leave both joints free.
4. Switch the PSU on and clear the mechanism's path.
5. Run `python final_validation.py collect` and type `RUN` when prompted.
6. Switch the PSU off after the six-second test.

The program verifies firmware identity and encoder calibration, performs a motor-off rest check, preserves all raw samples, simulates the frozen XML, produces plots and RMSE values, and writes `assessment.json` with PASS or FAIL.
