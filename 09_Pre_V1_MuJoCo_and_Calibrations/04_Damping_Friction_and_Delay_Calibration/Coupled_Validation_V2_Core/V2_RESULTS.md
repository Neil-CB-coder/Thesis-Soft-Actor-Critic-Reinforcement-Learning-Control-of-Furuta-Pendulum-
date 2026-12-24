# Model V2 result: Coulomb friction is not an accepted upgrade

Completed offline on 2026-09-04. No firmware upload or hardware movement was performed during Model V2 development.

## What changed

- `model.xml` adds native MuJoCo theta `frictionloss`.
- `coupled.py` fits motor gain, theta viscous damping, theta dry friction, and alpha damping. Each fit writes all four values into a self-contained candidate XML and records source hashes.
- `friction_profile.py` re-optimizes the other parameters at fixed friction values, using the reversed trial only as a diagnostic challenge.
- Original Desktop package and original XML remain unchanged.

## Data split

The fits use legacy forward-order trials 1–3, both positive-only replicates, and the negative-only trial. The reversed trial was not included in the fitting residual. It is a model-development challenge, not formal unseen validation, because its observed behavior motivated V2.

## Results

| Model | Reversed theta RMSE | Reversed alpha RMSE | Reversed theta velocity RMSE | Reversed alpha velocity RMSE |
|---|---:|---:|---:|---:|
| Original candidate | 2.936 deg | 2.086 deg | 9.181 deg/s | 17.743 deg/s |
| V2: fixed alpha damping | 2.971 deg | 2.151 deg | 9.285 deg/s | 18.047 deg/s |
| V2: fitted alpha damping | 3.002 deg | 1.676 deg | 9.246 deg/s | 14.268 deg/s |

The best four-parameter fit returned approximately:

- `K_tau = 0.24809074`
- `b_theta = 0.06380752`
- `tau_c = 0.00000100` (the search lower bound)
- `b_alpha = 0.001222858`
- log-parameter Jacobian condition number: approximately 84,488

Dry friction is not supported as the missing mechanism. It approaches zero, is poorly identifiable, and does not improve theta. Re-estimating alpha damping improves alpha but leaves the theta problem unresolved.

The fixed-friction sweep confirms the conclusion:

| Fixed dry friction (N m) | Re-optimized training cost | Predicted reversed theta shift |
|---|---:|---:|
| 0 | 0.039914 | -0.0005 deg |
| 0.0001 | 0.040186 | -0.0015 deg |
| 0.001 | 0.042713 | -0.1683 deg |
| 0.003 | 0.044961 | -0.3129 deg |
| 0.01 | 0.043957 | -0.4162 deg |
| 0.03 | 0.043818 | -0.4330 deg |

The hardware reversed shift was +3.7529 degrees. Nonzero dry friction worsens the fit and predicts the residual with the wrong sign.

## Decision and next evidence

Do not promote V2 to the validated model or use its fitted friction as a physical measurement. Preserve V1 as the current reference and this V2 package as a rejected model-development experiment.

The data establish pulse-order/state dependence; they do not isolate pendulum coupling as its cause. The source thesis XML explicitly uses preliminary uniform-arm and uniform-pendulum inertia approximations. PWM is a command rather than a direct measurement of motor torque. The next investigation should distinguish incorrect coupled inertial parameters from motor/driver input effects before adding another fitted term. A fresh final-validation input is still required after a defensible model is frozen.

The pendulum may continue to swing freely during coupled tests. Standardize the initial state near theta zero, alpha down, and both velocities near zero. No encoder recalibration is indicated by these results.

## Result locations

- `results/fit_20260904_162152_005761`: fixed-alpha V2 experiment
- `results/fit_20260904_162630_144861`: four-parameter V2 experiment
- `results/friction_profile_20260904_162935_890056`: fixed-friction sweep

The source `model.xml` is a starting template, not an accepted fitted model. The result directories contain the fitted candidate XML files.
