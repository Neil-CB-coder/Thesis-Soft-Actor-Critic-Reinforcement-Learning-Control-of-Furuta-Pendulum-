# Model V2: symmetric theta dry friction

Model V2 adds MuJoCo's native `frictionloss` to the theta joint. The parameter is a symmetric dry-friction torque magnitude, so the XML remains executable without a Python force callback. The fitter estimates motor gain `K_tau`, theta viscous damping `b_theta`, theta dry friction `tau_c`, and pendulum damping `b_alpha`. Re-estimating `b_alpha` tests whether the fixed earlier value suppresses the state-dependent pendulum motion seen before the second pulse.

The following recordings are model-development data because they have already influenced model selection:

- legacy forward-order trials 1–3
- positive-only replicates at `20260904_160039_812468` and `20260904_160408_935696`
- negative-only trial at `20260904_160612_832039`
- reversed-order trial at `20260904_160846_881798`

The first V2 fit uses the three forward-order trials and the three single-pulse trials. The reversed-order trial is used as a diagnostic challenge. Because its behavior motivated V2, it is not a formal unseen validation trial. A fresh hardware input will be collected only after the model structure and parameters are frozen.

Every fit stores the parameter values and source-file hashes in `parameters.json`, writes the fitted `damping`, `frictionloss`, and motor `gear` into `candidate.xml`, and reports position and derived-velocity errors.
