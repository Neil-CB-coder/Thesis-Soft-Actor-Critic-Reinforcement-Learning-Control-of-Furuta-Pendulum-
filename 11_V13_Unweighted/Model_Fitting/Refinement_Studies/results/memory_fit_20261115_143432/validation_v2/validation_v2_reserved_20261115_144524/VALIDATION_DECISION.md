# V13 reserved validation V2 decision

## Decision

Reject `memory_fit_20261115_143432` as the final high-fidelity V13 plant model
for policy training. Preserve the frozen candidate and its one-time validation
record. Do not refit this candidate using the validation trial.

This is an engineering model-selection decision. No preregistered numerical
pass threshold existed before the validation record was observed.

## Evidence

- The reserved profile completed normally with 649 samples, no firmware fault,
  and the intended +85, -95, +65, and -60 PWM sequence.
- Candidate and validation-profile hashes matched the frozen manifest.
- Theta RMSE was 3.073 deg, 1.85 times the development-identification mean and
  above the development maximum of 2.760 deg.
- Alpha RMSE was 7.333 deg. It remained within the development maximum but was
  1.19 times the development mean.
- Theta-rate RMSE was 7.770 deg/s and alpha-rate RMSE was 35.419 deg/s; both
  exceeded the corresponding development maxima.
- The first three settled theta directions matched hardware.
- After the final -60 PWM pulse, hardware settled at -2.373 deg while the model
  settled at +1.377 deg. This final sign mismatch repeats the consequential
  path-dependence problem that the refinement was intended to eliminate.
- The alpha waveform also shows materially different oscillation amplitude and
  phase during the mixed-pulse sequence.

## Interpretation

The stiction-memory structure improved development reproduction and captured
more of the reversal sequence than the earlier model, but it is not reliable
enough to claim high-fidelity prediction of unseen mixed-pulse hardware
behavior. The validation trial must remain held out from any subsequent fit.

## Recommended next direction

Stop attempting to certify a single deterministic nominal plant from these
records. For V13 policy development, use a single SAC policy trained with a
documented distribution of plausible actuator gains, dead zones, stiction,
delay/memory, damping, and directional asymmetry. This preserves the thesis
requirement for one SAC policy while treating the measured simulation-to-real
gap as uncertainty rather than concealing it through validation reuse.

Any future deterministic plant revision requires new development experiments
and a newly reserved validation profile.
