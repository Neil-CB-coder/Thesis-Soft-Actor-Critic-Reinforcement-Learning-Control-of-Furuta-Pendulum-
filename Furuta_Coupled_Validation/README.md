# Furuta coupled identification and validation

Both joints remain free. This package first estimates motor gain and arm damping, then evaluates a held-out trial. The included model is a starting model, not a validated plant. Its original arm parameters are not accepted calibration results.

## First action: verify the reused encoder calibration

1. Open `firmware/firmware.ino` in Arduino IDE and upload to the Nano with the motor supply OFF. The folder and sketch names match.
2. In a terminal in this folder, install the Python requirements in your simulation environment: `python -m pip install -r requirements.txt`.
3. Set `serial_port` in `config.json` (currently COM4). Close Arduino Serial Monitor.
4. Run `python coupled.py check` to compile the model.
5. Your existing calibration is already configured: alpha upright raw count 876, direction +1, derived downward raw count 2924. Theta remains 2832 with direction -1. Skip recalibration if the encoder mounting is unchanged. Only if calibration needs replacing, run `python coupled.py calibrate`, keeping motor power OFF. First let the pendulum hang down and settle. Then, from the front with the pendulum between you and the central motor, move it CLOCKWISE 15–60 degrees away from down and hold it. The script records the downward raw count and determines the raw encoder sign. No motor command is applied.
6. Run `python coupled.py monitor`. Check that down reads 180 degrees, upright reads 0 degrees modulo 360, and clockwise increases alpha. Check theta at the physical zero and counterclockwise from above. The monitor displays wrapped alpha; 359 to 0 is a normal wrap. Trial processing unwraps it.

The preserved theta calibration is raw count 2832, encoder direction -1, motor direction -1. Firmware also uses theta zero 2832; if changing this calibration, update BOTH firmware and config. Do not change only one.

## Conventions

- theta: positive counterclockwise from above; zero at the calibrated arm heading.
- alpha: zero upright, 180 degrees down; positive clockwise from your front view.
- MuJoCo alpha coordinate: `q_alpha = pi - alpha`; velocity: `qvel_alpha = -alpha_dot`. Theta needs no additional sign change after encoder conversion.
- Raw encoder counts are preserved. Small starting displacement is measured relative to the fixed calibration, not erased. Initial velocities are estimated from the first five samples; start near down with only small residual motion for this local estimate.
- Angles are continuous radians in trial CSVs. Output plots use degrees. Input is logical PWM / 255.
- Motor gain is applied once, in MuJoCo actuator gear. No pendulum weld or artificial holding force is present.

## Start with the existing data

Using the supplied calibration (provided encoder orientation has not changed since the original trials):

```text
python coupled.py import-legacy
python coupled.py fit data/legacy_converted/trial1.csv data/legacy_converted/trial2.csv
```

The three original hardware CSVs are preserved in `legacy_data`. Their original runner saved raw-positive alpha increments with ALPHA_DIRECTION=+1. The converter uses the newly verified encoder sign. If the hardware encoder has since been remounted or reversed, that sign cannot be assumed for the old recordings.

Legacy data lost the absolute starting alpha. Conversion assumes the initial position was downward. This is an explicit limitation, not recovered information.

Fit prints a new `results/fit_...` directory. Use its exact path:

```text
python coupled.py validate results/fit_YOUR_RUN/parameters.json data/legacy_converted/trial3.csv
```

Do not include Trial 3 in fitting. It has already been inspected during diagnosis; collect fresh data for final thesis validation, ideally with additional excitation conditions beyond repeated identical pulses.

## New hardware trials

Only after checking the encoder readings: both arm and pendulum FREE; arm within 5 degrees of zero, pendulum near down, arm path clear. Turn on the motor supply. Run:

```text
python coupled.py collect
```

Type RUN at the prompt to authorize ONE trial. The five-second experiment commands zero, +100 PWM from 0.75–0.95 seconds, zero, -100 from 2.00–2.20 seconds, then zero. Firmware stops at the five-second limit, encoder read failure, or |theta| >=30 degrees. STOP is accepted during running. Zero PWM coasts; it does not mechanically brake the arm. A software cutoff cannot prevent coast or overshoot.

Each trial gets a unique timestamped folder under `data`, containing raw.csv, trial.csv, and metadata.json. Interrupted trials retain raw data but are not promoted to complete trial.csv. Repeat separately as needed. Use two trial.csv files for fitting and a different one for validation.

## How fitting works

Three starting guesses feed bounded nonlinear least squares on log(K_tau) and log(b_theta). Both theta and alpha position errors enter the objective, normalized by each trial's angle excursion with a 5-degree floor. Each trial receives equal total weight. Filtered velocity errors are reported independently; they are not directly mixed with angle units in fitting. b_alpha starts fixed at 0.001543 and is provisional.

Simulation splits integration at every recorded timestamp and holds the previously recorded input between samples. All model states use the same angle conventions. Position-derived velocities receive the same 15 Hz filter in hardware and simulated reports.

Each fit writes parameters, convergence status, boundary flag, Jacobian condition number, results from all starting guesses, fitted file hashes, plots, and a portable candidate XML. A large condition number or disagreement between searches indicates uncertain parameters. The validation command rejects an exact copy of a fitting file by hash; it cannot detect every transformed duplicate, so maintain the experimental split yourself.

There is no automatic claim that validation passes. Assess arm/pendulum position and velocity errors, curve shape, repeatability, and whether errors are acceptable for your thesis. If this two-parameter model cannot match powered motion and coast, investigate motor/friction dynamics and inertial assumptions rather than forcing a fit or tuning on the holdout.

## Scope and limitations

The measured-model masses/inertias/geometry were preserved and remain hypotheses. No motor current measurement is available. The effective gain/damping model is approximate. The current model is specifically separate from the older SAC training XML; update training only after validation.

No existing THESIS file is modified. Firmware upload, encoder calibration, and powered experiments must be done on your hardware. Python dependency installation requires network access; Arduino IDE requires the Arduino AVR Boards platform for Nano.


## Direction-response diagnostic update

See `DIAGNOSTIC.md` before running new powered experiments. The updated firmware identifies as COUPLED_V3 and supports `positive`, `negative`, `reversed`, and the existing `forward` profiles. Upload the updated firmware with motor power off; Python refuses to run a diagnostic profile against the older firmware. Completed trials contain angles, both derived velocities, raw counts, timing, input, metadata, plots, and diagnostic summaries.
