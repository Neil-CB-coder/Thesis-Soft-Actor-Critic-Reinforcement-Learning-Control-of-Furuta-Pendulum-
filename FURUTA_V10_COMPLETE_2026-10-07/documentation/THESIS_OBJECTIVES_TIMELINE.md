# Furuta Pendulum Thesis Development Timeline

**Coverage:** work completed through October 7, 2026  
**Current state:** the centered, V8-dynamics SAC run with a +/-170 degree
simulation envelope is paused at the complete step-80,000 checkpoint.

This record groups the completed work under the four specific thesis
objectives. Items that support more than one objective are placed under their
primary objective and cross-referenced where useful. Failed trials and
superseded approaches are retained because they motivated later design changes.

## Objective status at a glance

| Objective | Current status | Evidence available | Main work still required |
|---|---|---|---|
| 1. Single-policy SAC for swing-up and stabilization | Substantially implemented; revised training is ongoing | V8 step-260,000 simulation result, one-policy actor export, V9 and centered retraining runs | Finish centered run, select checkpoint, repeat full validation |
| 2. Safety-aware framework with hard state bounds | Implemented in simulation and commissioned on hardware | Simulation termination/guard logic, Pi limits, Nano watchdog and faults, staged commissioning logs, Enter emergency stop | Align the future hardware envelope with the selected trained policy and revalidate |
| 3. Continual online adaptation with retained prior-condition replay | Infrastructure only; experiment not yet performed | Replay buffer, checkpoint/resume including replay state, logging and model-identification traces | Define payload/disturbance sequence, implement bounded online updates, retain transitions across conditions, run experiment |
| 4. Evaluate swing-up and stabilization metrics under each condition | Nominal simulation evaluation implemented; partial hardware evidence collected | Evaluation CSV/JSON files, V8 metrics, V9 comparisons, hardware commissioning logs | Run repeated full-duration trials for every payload/disturbance condition and report distributions |

---

## Objective 1 — Develop one SAC policy for swing-up and stabilization

### August 26 to September 7, 2026 — SAC software foundation

- Implemented the actor and twin-critic neural networks with 256-unit hidden
  layers, squashed-Gaussian continuous action output, target critics, automatic
  entropy tuning, and Adam optimization.
- Implemented a replay buffer and the SAC update loop.
- Defined the five-element observation used by the single policy:
  `[theta/theta_limit, sin(alpha), cos(alpha), theta_dot/scale,
  alpha_dot/scale]`.
- Used one normalized continuous action in `[-1, 1]`, mapped to requested PWM.
- Locked dependency versions for reproducible training.

### September 3 to 13, 2026 — Simulation model and V8 offline pretraining

- Built the MuJoCo rotary inverted-pendulum environment at a 500 Hz physics
  rate and 100 Hz control rate.
- Incorporated measured positive/negative PWM dead zones and asymmetric motor
  authority into `hardware_supported_v3`.
- Added the periodic sine/cosine pendulum representation and the physically
  scaled pendulum-energy reward.
- Used a reset-state curriculum containing downward, uniform, middle, and
  upright initial conditions. This curriculum changed initial states but did
  not switch controllers.
- Generated 20 successful CEM rollouts containing 16,000 transitions and used
  them to seed offline SAC replay. CEM supplied examples only; the deployed
  controller remained one SAC actor.
- Trained V8 for 270,000 environment steps and saved/evaluated checkpoints
  every 10,000 steps.
- Selected step 260,000 instead of the final checkpoint because it gave the
  best recorded safety/performance tradeoff among the successful late
  checkpoints.
- Confirmed that the same deterministic policy performed downward swing-up,
  recovery, and upright stabilization without a hand-coded controller switch.

### September 23, 2026 — V8 reproducibility and visualization package

- Packaged the V8 environment, selected checkpoint, training logs,
  dependencies, evaluation scripts, replay-generation script, and model files.
- Exported the deterministic actor to NumPy format for Raspberry Pi inference.
- Created a MuJoCo viewer and launcher for visually checking the selected V8
  policy.
- Documented a CAD-versus-training-model arm-length discrepancy that must be
  considered when interpreting simulation-to-hardware transfer.

### October 2 to 5, 2026 — V9 simulation correction attempts

- Used hardware observations showing swing-up followed by circling/jitter
  instead of stable capture to motivate a new simulation model and training
  attempt.
- Kept the requested architecture as one SAC policy; no runtime hybrid,
  energy-shaping controller, or policy switch was introduced.
- Added actuator/damping randomization and command-delay variation in the
  `hardware_fit_v4` environment.
- Trained `v9_hardware_recalibrated` to step 60,000. Its last primary
  evaluation recorded 90% swing-up success but no sustained balance.
- Added near-upright capture penalties for alpha velocity, theta velocity, and
  action changes, then trained `v9_capture_recalibrated` to step 180,000.
- The V9 capture checkpoint achieved 100% nominal simulated swing-up, about
  0.95 s mean swing-up time, about 4.76 s mean stabilization time, and about
  8.30 s mean balance time in its final primary evaluation.
- Rendered a V9 MuJoCo demonstration and contact sheet. A deterministic
  demonstration from the selected V9 checkpoint recorded swing-up in 1.08 s,
  8.54 s balance time, and 55.56 degrees maximum absolute theta.

### October 6, 2026 — Return to V8 dynamics and centered-objective correction

- Hardware testing showed that V9 struggled to swing up while V8 still behaved
  normally, so the exact V8 XML, actuator map, seed, and locked Python library
  versions were restored for a controlled comparison.
- Replayed the failed V9 hardware PWM trace through both models. The V8 model
  had lower open-loop theta error (10.57 degrees RMSE) than the V9 model
  (19.03 degrees RMSE), supporting the return to V8 dynamics.
- Verified that the original V8 policy's off-center behavior also existed in
  simulation: after stabilization, all ten evaluated episodes remained on the
  positive/CCW side, averaging about +33 degrees theta.
- Identified the cause in the task definition: the V8 stable bonus required
  upright alpha and low alpha velocity but did not require centered theta or
  low theta velocity.
- Added centered stabilization criteria without changing the five-state policy
  or single-action architecture:
  - theta within +/-15 degrees;
  - theta velocity within +/-30 degrees/s;
  - alpha within +/-10 degrees upright;
  - alpha velocity within +/-20 degrees/s.
- Increased the global theta penalty and added a near-upright continuous theta
  centering penalty.
- Tested a +/-100 degree training limit, found that it constrained early
  exploration, and preserved that interrupted run for comparison.
- Started a fresh run with the V8 dynamics, +/-170 degree hard simulation
  limit, +/-140 degree soft guard, centered reward, 270,000-step budget, and
  the original V8 seed.
- Paused this run on request. The last complete checkpoint is step 80,000; the
  stronger swing-up checkpoint so far is step 60,000.

### Current Objective 1 conclusion

The one-policy SAC requirement has been maintained throughout. V8 established
nominal single-policy feasibility, while the current centered retraining aims
to correct the observed CCW stabilization bias before another deployment.

---

## Objective 2 — Implement the supervisory safety envelope

### September 13 to 23, 2026 — Simulation safety envelope

- Added a hard simulated theta termination and a large terminal reward penalty.
- Added a quadratic soft theta guard before the hard boundary and logged both
  sample-level and episode-level guard activation.
- V8 used a +/-155 degree hard simulation limit, +/-130 degree soft guard,
  guard weight 3, and terminal penalty 750.
- Logged theta-limit termination separately from the normal 10-second time
  truncation so replay terminal flags preserved the intended SAC semantics.

### September 23 to 29, 2026 — Hardware safety architecture

- Prepared a Raspberry Pi controller for 100 Hz deterministic actor inference,
  state estimation, command sequencing, safety checks, and CSV logging.
- Prepared microcontroller firmware to read both AS5600 encoders through the
  TCA9548A, drive the motor, clamp PWM, and independently disarm on faults.
- Implemented independent microcontroller safeguards:
  - command watchdog after 60 ms without a valid command;
  - theta-limit fault;
  - encoder-read fault;
  - malformed-command fault;
  - safe-start-pose requirement;
  - PWM forced to zero and motor disarmed on a fault.
- Retained STM32 migration/build artifacts, while the actual staged tests in
  this work used the Arduino Nano envelope firmware.
- Added preflight identity/calibration checks so the Pi refuses incompatible
  firmware or configuration.

### September 29, 2026 — Motor-off and direction validation

- Ran the motor-off safety test with the PSU disconnected.
- Verified preflight, the 60 ms command watchdog, PWM return to zero, and theta
  cutoff behavior.
- Ran short +60 and -60 PWM direction tests after the apparatus and PSU were
  prepared; both reported the expected theta direction.
- Ran actor self-test to confirm checkpoint loading, observation construction,
  policy action, unclipped PWM, and commissioning cap.
- Discarded an invalid powered-run log after discovering that the motor PSU had
  not been connected, then repeated the commissioning procedure.

### September 30, 2026 — Staged commissioning and emergency stop

- Added a terminal-based emergency stop: pressing Enter sends `STOP`, causes
  PWM zero, and disarms the Nano.
- Corrected stop verification so the Pi waits for and reports Nano acknowledgement
  at PWM zero instead of printing the previous commanded PWM.
- Verified the motor-off monitor and encoder telemetry at 100 Hz.
- Updated the Nano envelope firmware to permit staged tests up to +/-255 PWM
  while independently stopping at +/-110 degrees theta.
- Verified the firmware safety cutoff, watchdog, and reset/arming behavior.
- Ran fixed commissioning stages:
  - Stage 1: +/-100 PWM, +/-30 degrees, 1.0 s;
  - Stage 3: +/-200 PWM, +/-75 degrees, 2.5 s;
  - Stage 3B diagnostic: +/-200 PWM, +/-100 degrees, 4.0 s;
  - Stage 4: +/-255 PWM, +/-100 degrees, 4.0 s;
  - Stage 4B capture-slew test: +/-255 PWM, +/-100 degrees, 4.0 s.
- Corrected the hardware alpha sign after Stage 3 comparison so deployment
  matched the MuJoCo counterclockwise-positive convention.
- Stage 4 completed its four-second run without a safety termination, and the
  pendulum was observed to swing up and balance.

### October 2 to 6, 2026 — Safety behavior during transfer testing

- Added action-slew limiting near upright in Stage 4B to reduce abrupt capture
  commands while retaining one SAC policy.
- Observed a Stage 4B run that swung up but circled rather than balancing; the
  host theta limit stopped the run as designed.
- Deployed the V9 package with the same Nano firmware and repeated actor
  self-test, motor-off monitoring, emergency-stop verification, and guarded
  commissioning.
- Captured a V9 failure run that stopped on the Pi software theta limit, with
  the Nano confirming PWM zero and remaining fault-free.
- Rechecked V8 on the same hardware and observed normal behavior, helping
  isolate the problem to policy/environment transfer rather than the safety
  firmware.
- Documented the distinction between Pi software stops and latched Nano faults:
  `FAULT_THETA_LIMIT` (code 2), `FAULT_ENCODER` (code 3), watchdog, command,
  and start-pose faults.

### October 6, 2026 — Revised training safety envelope

- Preserved centered stabilization at +/-15 degrees while widening training
  exploration to a +/-170 degree hard limit.
- Added a quadratic soft guard beginning at +/-140 degrees. With weight 5, its
  penalty is 0 at 140 degrees, 1.25 at 155 degrees, and 5 at 170 degrees before
  the separate 750-point terminal penalty.
- Validated that 169 degrees does not terminate and 171 degrees does.
- This +/-170 degree limit currently exists only in simulation. Hardware Pi and
  Nano limits were not changed.

### Current Objective 2 conclusion

The framework has layered safeguards in simulation, on the Pi, and in the
microcontroller. The future selected actor still requires a new staged hardware
commissioning sequence before any hardware limit is widened.

---

## Objective 3 — Continual online adaptation with retained replay

### Completed supporting infrastructure

- Implemented a 120,000-transition SAC replay buffer.
- Implemented checkpointing that saves the actor, critics, target critics,
  entropy state, optimizer state, replay-buffer contents, global step, episode,
  and random-number-generator states.
- Implemented resume-from-checkpoint so training can continue with the prior
  replay distribution rather than restarting with an empty buffer.
- Demonstrated pause/resume workflow during simulation training.
- Implemented hardware CSV/JSON logging suitable for converting future
  condition trials into transitions.
- Retained the failed V9 hardware trace as a rejection/model-comparison record.
  It was intentionally not inserted into replay as a successful demonstration.
- Implemented simulation domain randomization over directional motor authority,
  damping, and command delay in the V9 experiment. This is robustness training,
  not continual online hardware adaptation.

### Work not yet completed for Objective 3

- No ordered payload/disturbance condition sequence has been formally defined.
- No online SAC gradient updates have been run on the Raspberry Pi or against
  live hardware data.
- No bounded hardware replay buffer has yet retained transitions from condition
  1 while adapting to conditions 2, 3, and later conditions.
- No comparison has yet measured retained performance versus catastrophic
  forgetting after adaptation.
- The deployed Pi runtime currently performs NumPy actor inference and logging;
  it does not run SAC replay or optimizer updates.

### Current Objective 3 conclusion

The replay and resumption mechanisms required for continual learning exist in
the offline training code, but the thesis's continual online adaptation
experiment remains pending. Offline CEM seeding, domain randomization, model
recalibration, and checkpoint resumption should be described as precursors,
not as completion of this objective.

---

## Objective 4 — Evaluate swing-up and stabilization performance

### Evaluation system implemented

- Added deterministic evaluation every 10,000 training steps.
- Added separate downward, upright, and middle initialization evaluations.
- Logged per-step and per-episode CSV files plus JSON summaries.
- Implemented the requested primary metrics:
  - swing-up success rate;
  - swing-up time;
  - stabilization time;
  - balance time.
- Also logged cumulative reward, closest upright approach, maximum absolute
  theta, mean requested action, soft-guard activation, and hard-limit
  activation.
- Saved every checkpoint so the best checkpoint can be selected instead of
  assuming that the final training step is best.

### September 13, 2026 — V8 nominal simulation baseline

- Selected step 260,000 from ten deterministic downward episodes:
  - swing-up success: 100%;
  - mean swing-up time: 2.417 s;
  - mean stabilization time: 2.512 s;
  - mean balance time: 7.498 s of each 10 s episode;
  - mean maximum absolute theta: 84.117 degrees;
  - maximum observed absolute theta: 87.668 degrees;
  - soft-guard episode rate: 0%;
  - hard-limit rate: 0%.
- Upright-start and middle-start evaluations also recorded 100% success.

### September 29 to October 2, 2026 — Hardware commissioning evidence

- Saved direction-test, motor-off monitor, safety-test, and staged commissioning
  logs.
- The successful V8 Stage 4 hardware run completed four seconds and was
  observed to swing up and balance.
- In the saved successful V8 Stage 4 trace, the pendulum reached within about
  5 degrees of upright at approximately 0.84 s and stayed within 76.82 degrees
  absolute theta over the run.
- Stage 3/3B/4/4B comparisons exposed alpha-sign, motor-authority, capture, and
  theta-drift issues that were not apparent from aggregate simulation success.
- These were commissioning trials, not yet the repeated 10-second condition
  matrix required for the final thesis evaluation.

### October 3 to 6, 2026 — V9 and model-comparison evaluation

- Evaluated V9 checkpoints in downward, upright, and middle modes and rendered
  a deterministic visual demonstration.
- V9 simulation results looked strong, but the October 6 hardware run failed to
  reproduce them: it never entered the +/-5 degree upright region and stopped
  at the software theta limit after about 1.845 s.
- Compared the same recorded hardware trace against the V8 and V9 models using
  teacher-forced one-step prediction and open-loop PWM replay.
- Rechecked V8 hardware behavior to provide an A/B reference under the same
  apparatus.

### October 6, 2026 — Centered +/-170 degree run, currently paused

- Step 40,000 approached upright to 14.53 degrees without guard or hard-limit
  activation.
- Step 60,000 achieved 100% swing-up success, mean swing-up time about 5.31 s,
  closest approach about 0.20 degrees, and no guard or hard-limit activation,
  but it did not yet sustain centered balance.
- Step 70,000 regressed to 0% swing-up, illustrating normal SAC checkpoint
  variability and the need for checkpoint selection.
- Step 80,000 achieved 20% swing-up success and brief mean balance time of
  0.056 s, with no guard or hard-limit activation.
- Training was paused after step 80,000. Steps after that checkpoint were not
  retained.

### Work not yet completed for Objective 4

- Define the payload masses and disturbance cases, their order, repetitions,
  and acceptance criteria.
- Complete the centered training run and select a checkpoint using all three
  simulation evaluation modes.
- Run robustness evaluation across parameter variations before hardware use.
- Execute repeated full-duration hardware trials for the baseline and every
  payload/disturbance condition.
- Report mean, standard deviation, success count, failure/termination reason,
  and confidence intervals where appropriate for all four required metrics.
- Compare pre-adaptation, immediate post-change, and post-adaptation performance
  while checking retention on earlier conditions.

---

## Recommended next thesis sequence

1. Resume the centered +/-170 degree simulation run from step 80,000 and train
   to the planned 270,000-step ceiling.
2. Select the best checkpoint using downward, upright, and middle evaluations,
   centered-balance criteria, theta use, and safety activation rather than the
   final step alone.
3. Freeze that checkpoint as the revised offline-pretrained baseline for
   Objectives 1 and 2.
4. Define the exact payload/disturbance sequence and a conservative online SAC
   update protocol that retains prior-condition replay for Objective 3.
5. Establish a repeated-trial evaluation matrix and compute all four required
   metrics for the baseline and every adaptation condition for Objective 4.

## Principal evidence locations

- Original V8 package: `C:/Users/Neil Christian/Desktop/Furuta V8 Complete Package 2026-09-13`
- V8 selected-checkpoint record: `training_runs/v8_cem_seeded_20260913/BEST_CHECKPOINT.json` inside the V8 package
- V8 hardware logs: `HARDWARE_DEPLOYMENT/hardware_logs` inside the V8 package
- Current recalibration workspace: `single_sac_recalibration`
- Failed V9 hardware trace: `single_sac_recalibration/hardware_logs/v9_hardware_failure_20261006_154342.csv`
- V8-versus-V9 trace comparison: `single_sac_recalibration/artifacts/v9_failure_model_comparison.json`
- Current centered configuration: `single_sac_recalibration/configs/sac_v9_v8_centered_170deg_270k.json`
- Current paused run: `single_sac_recalibration/training_runs/v9_v8_centered_170deg_270k`
- Latest resumable checkpoint: `single_sac_recalibration/training_runs/v9_v8_centered_170deg_270k/checkpoints/step_000080000.pt`
