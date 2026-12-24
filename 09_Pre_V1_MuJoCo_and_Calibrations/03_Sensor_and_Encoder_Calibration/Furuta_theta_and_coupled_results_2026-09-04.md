# Theta check and coupled-model results — 2026-09-04

## Manual theta direction check

The user was instructed to hold the arm at its reference position, move counterclockwise as viewed from above, return near zero, then move clockwise. Motor power was to remain off. Only firmware STREAM and STOP commands were sent; no powered pulse trial was requested.

| Position in the instructed sequence | Theta | Raw theta count |
|---|---:|---:|
| Initial reference hold | +0.62 deg | 2825 |
| Counterclockwise excursion | +22.76 deg | 2573 |
| Near reference on return | +0.62 deg | 2825 |
| Clockwise excursion | -23.29 deg | 3097 |

The retained samples cover approximately the first 7.06 seconds of the 30-second capture. After an interruption, the process output could no longer be retrieved. The recorded positive and negative excursions are sufficient to confirm the intended signs for the instructed movement. This is not a precision angle calibration using an independent instrument.

Keep theta zero count 2832 and theta direction -1. The initial 0.62-degree deviation does not justify changing the stored zero from this manual placement alone. Alpha direction/reference had been checked separately.

## Model check

The actual Desktop package compiled successfully: `Model compiled. Both joints free. nq= 2 nv= 2`.

## Coupled parameter identification

Trials 1 and 2 were converted to the verified angle convention and used for fitting. Trial 3 was excluded from fitting. Existing raw CSVs were not modified. Legacy conversion assumes the pendulum was initially downward because the original recorder did not preserve absolute alpha.

| Parameter | Candidate value | Unit |
|---|---:|---|
| Effective motor gain K_tau | 0.2806405194 | N m per normalized command |
| Effective arm damping b_theta | 0.07031567384 | N m s/rad |
| Pendulum damping b_alpha | 0.001543, held fixed provisionally | N m s/rad |

All three starting guesses converged to essentially the same parameters. The optimum did not hit the search boundary. The log-parameter residual Jacobian condition number was 9.07; this is a local numerical diagnostic, not an uncertainty bound or proof that the physical model is correct.

## Trial 3 held-out evaluation

| Signal | RMSE |
|---|---:|
| Theta | 3.296 deg |
| Alpha | 2.062 deg |
| Theta velocity | 8.940 deg/s |
| Alpha velocity | 17.868 deg/s |

The improvement is substantial, but the remaining curve errors are systematic. Do not label this candidate fully validated or move to final SAC training on this evidence alone.

## Remaining discrepancy

| Trial | Initial theta, mean before 0.5 s | Final theta, mean after 4.5 s | Net hardware shift |
|---|---:|---:|---:|
| 1 | -1.058 deg | -5.019 deg | -3.961 deg |
| 2 | -1.143 deg | -5.361 deg | -4.219 deg |
| 3 | -1.318 deg | -5.625 deg | -4.307 deg |

The recorded positive and negative normalized-input integrals are each about 0.0786 seconds in magnitude, balanced within 0.1% in every trial. In contrast, the fitted symmetric gain-plus-viscous-damping model returns almost to the initial arm angle. The same mismatch is present in fitting Trials 1 and 2, so it is not unique to the holdout.

The data show that the present model fails to reproduce the net arm displacement. Possible explanations include direction-dependent actuator response, nonlinear friction, or an unmodeled external torque; these data do not isolate which explanation is correct. Adding damping alone is not a demonstrated remedy.

The next diagnostic should compare equal clockwise and counterclockwise excitations starting from comparable rest states, including reversing pulse order. Any model changes guided by these results need fresh data for final validation, since Trial 3 has now been inspected.

## Files on Desktop

Results folder: `Desktop/Furuta_Coupled_Validation/results/fit_20260904_144941_477488`

- `parameters.json`: candidate parameters and optimizer diagnostics
- `candidate.xml`: fitted two-joint model
- `identification1_*.png`, `identification2_*.png`: fitting plots
- `validation_20260904_145011_309192/holdout_*.png`: held-out plots

No new powered hardware experiment was performed for this analysis.
