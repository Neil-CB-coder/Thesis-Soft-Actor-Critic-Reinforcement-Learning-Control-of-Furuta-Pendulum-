# Furuta Pendulum Thesis Project — Comprehensive Chat Record

**Record date:** 2026-11-09  
**Project owner:** Neil Christian  
**System:** Rotary inverted pendulum (Furuta pendulum), Raspberry Pi 5, Arduino Nano, TCA9548A, two AS5600 encoders, motor driver, SAC control  
**Primary controller families discussed:** V8, V9, V10, V11, and the delay-aware V8 candidate

> This document is a comprehensive chronological reconstruction of the project
> discussion. It preserves the technical decisions, results, file locations,
> problems, and next actions from the chat. It is not a word-for-word transcript
> or a replacement for the original CSV/JSON logs, source code, or thesis paper.

---

## 1. Thesis objectives discussed

The original specific objectives were:

1. Develop a SAC controller with a single policy for swing-up and stabilization,
   pretrained offline on a simulation model of the rotary inverted pendulum.
2. Implement a safety-aware online learning framework with a supervisory safety
   envelope consisting of hard bounds on state variables.
3. Implement continual online adaptation across a defined sequence of payload
   and disturbance conditions by retaining prior-condition transitions in the
   SAC replay buffer.
4. Evaluate swing-up time, swing-up success rate, stabilization time, and
   balance time under each condition.

### Scope and methodology decisions made later

- Objective 1 remains centered on a **single SAC policy** per controller: no
  runtime hybrid swing-up/balance controller.
- The Nano and RPi provide safety supervision; the actor network remains the
  sole policy controller during an episode.
- The experimental scope was reduced to two principal hardware conditions:
  unweighted and one weighted condition.
- The defined payload is approximately **50 g located 250 mm from the pendulum
  hinge**.
- Weighted and unweighted policies were ultimately treated as separate,
  condition-specific actors because the policy observation does not directly
  contain payload mass or payload position.
- Objective 4 was explicitly retained without rewording.
- The original continual-retention wording in Objective 3 requires revision if
  the final method uses separate actors/replay buffers. The agreed framing was
  hardware-informed sim-to-real adaptation using hardware episodes to identify
  model mismatch and guide subsequent simulation fine-tuning.
- Hardware stochastic episodes were not represented as extensive unconstrained
  learning on the physical apparatus. They were limited, safety-supervised data
  collection and validation runs.

---

## 2. Core control and observation conventions

### Five-state SAC observation

The policy uses five numerical inputs rather than four because the periodic
pendulum angle is encoded with sine and cosine:

1. Rotary-arm angle, theta
2. Sine of pendulum angle, alpha
3. Cosine of pendulum angle, alpha
4. Rotary-arm angular velocity, theta-dot
5. Pendulum angular velocity, alpha-dot

This avoids a discontinuity at the angle wrap boundary. The actor self-tests
showed the downward observation in a form similar to:

```text
[0, approximately 0, -1, 0, 0]
```

### Deterministic evaluation

- Deterministic evaluation uses the actor's mean action rather than sampling
  from its exploration distribution.
- It does not permanently set an epsilon parameter to zero; SAC exploration is
  stochastic policy sampling, not epsilon-greedy action selection.
- Evaluation every fixed number of training steps was used to compare
  checkpoints without changing the training policy.
- For the thesis hardware protocol, training/adaptation runs and final
  deterministic evaluation runs should remain clearly separated.

### Reward-function discussions

The reward design discussed during the project included:

- Upright-angle reward
- Centered rotary-arm behavior
- Stabilization and velocity penalties
- Action/control regularization
- Energy-related swing-up shaping
- Safety/theta-limit penalties or soft training penalties

The energy term was discussed as a measure of the pendulum's energy relative to
the desired upright energy. Exact coefficients and implementation details must
be cited from the final environment source rather than reconstructed from this
summary.

### Theta convention and guard

- Theta is measured from the centered arm position.
- The proposed and implemented final firmware guard was approximately
  **-170 degrees to +170 degrees**.
- This is a total allowed region of approximately 340 degrees, not a 170-degree
  total span.
- A softer training penalty/guard region was incorporated into later simulation
  work to discourage the controller from living near the hard cutoff.

---

## 3. Initial V8 deployment and commissioning

### Direction and self-test work

- A short direction test applied negative PWM and confirmed the expected theta
  direction.
- The V8 actor self-test passed using the original checkpoint:

```text
actor_v8_step260000.npz
checkpoint step: 260000
```

- The original policy remained a single SAC actor without runtime hybrid logic.
- Initial commissioning was temporarily invalid because the motor PSU had not
  been connected. The associated log was treated as invalid and the test was
  repeated.

### Emergency stop and safety behavior

- An Enter-key emergency stop was added to the RPi commissioning interface.
- The terminal could be focused and Enter pressed at any time to request STOP.
- The software was later improved to verify the Nano acknowledgement and report
  an actual stopped state such as `armed=0` and `PWM=0`.
- The Arduino Nano remained the independent final guard against dangerous theta
  travel, command loss, encoder faults, and unsafe arming conditions.

### Staged commissioning envelopes

The controller was tested through progressively larger envelopes, including:

- Stage 1: approximately 100 PWM and 30-degree theta region
- Stage 2: intermediate PWM/theta envelope
- Stage 3: approximately 200 PWM and 75-degree theta region
- Stage 3b: approximately 200 PWM and 100-degree theta region
- Stage 4: approximately 255 PWM and 100-degree theta region

Early stages frequently ended because the software theta limit was reached.
Those terminations showed that the stop path worked, but also meant the episode
ended before the full learned swing-up trajectory could develop.

### Successful V8 result

The full Stage 4 V8 run at 255 PWM successfully swung the pendulum up and
balanced it. This became the key hardware baseline. CSV and JSON files were
copied from the RPi to the PC for later analysis.

### V8 behavior limitations

- V8 could swing up and balance, but its upright behavior often had noticeable
  jitter.
- It sometimes leaned toward the counterclockwise side and failed to return
  sufficiently toward the clockwise direction.
- This could push theta toward the safety limit and terminate the episode.
- Later hardware instability was partly traced to loose mechanical screws. V8
  behavior improved after the rotating-arm hardware was tightened.

---

## 4. Nano firmware and safety architecture

The Nano firmware developed into a policy-neutral universal safety guard usable
with both the unweighted V8 and weighted V11 packages.

### Principal safety functions

- Independent theta cutoff
- Encoder communication fault detection
- Start-pose validation
- Command watchdog
- PWM hard limit
- STOP/disarm behavior
- Motor output forced to zero following a fault
- Policy-neutral switching between weighted and unweighted RPi controllers

### Watchdog

The command watchdog stops the motor if fresh commands stop arriving. The
operational design used a short timeout on the order of 60 ms, corresponding to
several missed 100 Hz control cycles. This protects against an RPi crash,
serial disconnection, frozen process, or delayed command stream.

### Firmware versus software theta limits

- The **software theta limit** is enforced by the RPi controller and can be
  tighter for a particular commissioning stage.
- The **firmware theta limit** is the Nano's final independent hard cutoff.
- Reaching the software limit should result in STOP, Nano disarm, and verified
  PWM zero.
- A firmware `THETA_LIMIT` fault means the Nano itself measured theta beyond its
  configured hard cutoff.
- A firmware `ENCODER` fault means an encoder transaction failed; it is not the
  same as an out-of-range physical angle.

---

## 5. V9 development and hardware outcome

- V9 was trained as a single SAC policy with no runtime hybrid controller.
- Its self-test passed, and the actor was deployed to a separate RPi package.
- A monitor test showed functioning sensors and serial communication.
- At full-power hardware commissioning, V9 struggled to swing up reliably and
  sometimes entered continuous rotation described as a helicopter-like motion.
- The V9 checkpoint discussed in deployment was around step 180000.
- Additional training was considered, including training to approximately
  260000 steps to match V8, but the hardware behavior showed that checkpoint
  step alone was not the only issue.
- Possible model/environment mismatch was investigated rather than modifying
  the deployed actor blindly.

---

## 6. V10 development and hardware outcome

- The later training line was named V10.
- Theta-centering/soft-limit behavior was incorporated into the training
  discussion, with approximately +/-170 degrees selected as the practical
  training/safety region.
- V8 and V10 best checkpoints were compared using evaluation statistics.
- A MuJoCo visualization of V10 was created or requested alongside locating the
  existing V8 visualization.
- V10 was packaged for RPi deployment and passed self-test.
- On hardware, V10 reproduced behavior similar to V9, including excessive
  spinning/helicopter-like rotation.
- The decision was made to return to the original V8 as the dependable
  unweighted hardware controller.

---

## 7. Simulation-to-hardware validation and RMSE work

The project included coupled-model validation and comparison of encoder/hardware
states against simulation states.

### Quantities compared

- Theta
- Alpha
- Theta-dot
- Alpha-dot
- Input/PWM profile

### Validation pulse clarification

Some plots showed only small pulse values such as 10 and 0. These represented
the selected validation input profile for those particular trials and were not
the same as full commissioning PWM commands.

### Archive location

The system-identification and RMSE material was consolidated under:

```text
Furuta Technical Archive/07_Graphs_and_Data/System_Identification_and_RMSE/
```

Initial MuJoCo assets, sensor calibration work, and damping calibration work
from before V1 were later placed under:

```text
Furuta Technical Archive/09_Pre_V1_MuJoCo_and_Calibrations/
```

---

## 8. V8 online-learning and hardware-adaptation phase

### Initial preparation

- The original V8 step-260000 checkpoint was used as the starting policy.
- A separate online-learning controller/package was prepared.
- Self-test and motor-disabled monitoring were completed before powered runs.
- The user retained V9 and V10 directories on the RPi; their presence did not
  affect V8 as long as the correct working directory, controller, actor, and
  configuration were used.

### Stochastic versus deterministic episodes

- Stochastic episodes sampled from the SAC action distribution and were used
  for controlled exploration/data collection.
- Deterministic episodes used the policy mean and were used for evaluation.
- Seeds were labeled simply as 01, 02, 03, 04, 05, and later higher values.
- A seed fixes the repeatable random-number sequence; it does not inherently
  represent a better policy.
- Visually promising seeds included 3, 10, 13, and 15 at different stages of
  testing, but formal selection should rely on logged metrics, not visual
  observation alone.

### Nominal/unweighted group

- Multiple stochastic nominal episodes were run and copied to the PC.
- Deterministic nominal runs were also collected.
- Files were grouped into a nominal hardware condition for later stratified
  analysis.

### Weighted condition

- Payload: approximately 50 g
- Radial position: approximately 250 mm from the pendulum hinge
- Weighted stochastic and deterministic episodes were collected in batches.
- Seed-specific actor/config filenames were generated during online updates.
- Several missing-file errors resulted from filename mismatches, especially
  between requested update numbers and files actually produced on the RPi.
- Commands were corrected by listing exact filenames before self-test or
  evaluation.

### Replay buffer discussions

- Replay buffers were stored as training artifacts rather than inside the actor
  `.npz` alone.
- V8 and V11 ultimately had separate actors and effectively separate condition
  histories.
- Because weighted and unweighted actors were separated, the original claim of
  one continually adapting policy retaining all prior-condition transitions was
  no longer an exact description of the implemented method.

### Automated episode runner

An automated hardware episode loop was designed to reduce repetitive manual
command entry:

1. Display a waiting prompt.
2. User physically realigns the pendulum and arm.
3. User presses Enter when ready; no repeated `RUN V8 EPISODE` phrase required.
4. Preflight verifies safe pose and encoder state.
5. Episode runs until duration completion, theta limit, fault, or user stop.
6. CSV and JSON are saved separately for every episode.
7. The program returns to the same waiting prompt after any normal termination.
8. If the apparatus is not properly aligned, preflight rejects the episode and
   returns to waiting rather than arming the motor.
9. A separate stop command exits the endless loop.

### Outcome of extended online batches

- Additional groups of five and later twenty episodes were collected.
- Some five-second episodes were attempted to provide more behavior per run.
- Later batches did not produce sufficiently helpful new behavior.
- Conservative updates and deterministic evaluations still failed to produce
  reliable weighted swing-up in the V8 line.
- This motivated further environment correction and simulation work rather
  than continuing unlimited hardware exploration.

---

## 9. V11 weighted delay-aware controller

### Motivation

V11 was developed after weighted V8 adaptation did not reliably swing up and
stabilize. The simulation was modified to better represent hardware delay and
the weighted condition.

### Delay awareness

Delay-aware training accounted for the fact that an action is not applied and
observed instantaneously on the physical system. Sources include serial
communication, control-loop timing, motor/driver response, sensing, filtering,
and computation.

### Training and simulation result

- Simulation work continued until the policy demonstrated swing-up and
  stabilization under the target weighted condition.
- Tolerance was adjusted when overly strict success criteria rejected visually
  useful controllers.
- The V11 hardware package, configurations, actor, and matching safety settings
  were prepared for the RPi.

### Hardware result

- Stage tests began with low power and progressed toward the full configuration.
- A low-power stage could end at the software theta limit after only small
  movement; that did not prove that the final actor was incapable of swing-up.
- The full V11 run was attempted directly after verification.
- The weighted V11 controller was reported to **balance beautifully** in the
  successful hardware test.

### Policy separation decision

- V11 was designed for the weighted plant and was not assumed to be equally
  reliable unweighted.
- The policy cannot infer payload mass directly because mass is absent from the
  observation.
- The practical recommendation was to keep V8 for unweighted operation and V11
  for the 50 g/250 mm condition, using the same policy-neutral Nano safety
  firmware.

---

## 10. Delay-aware V8 candidate

- A new V8-derived unweighted policy was proposed to reduce the familiar
  upright jitter while preserving the original V8 swing-up ability.
- Delay-aware state/history features were investigated rather than introducing
  a runtime hybrid controller.
- The unweighted plant/model used for the original V8 family remained the basis
  of this line.
- Simulation training was extended, including a candidate at approximately
  400000 steps.
- The candidate was archived under:

```text
Furuta Technical Archive/01_RPi_Implementations/
V8_Delay_Aware_Unweighted_400k_Candidate/
```

- Hardware validation was delayed when the apparatus began behaving abnormally
  and sensor/magnet alignment became suspect.

---

## 11. Hardware mechanical and sensor incidents

### Mechanical issue

- A loose screw on the rotating-arm assembly was discovered after erratic
  behavior.
- Tightening the screws substantially restored expected V8 behavior.
- V10 still behaved abnormally after the mechanical repair, supporting the
  decision to keep the original V8 rather than attributing all V10 problems to
  mechanics.

### Suspected magnet displacement

- After repeated high-jitter runs, the apparatus suddenly became unable to
  swing up and balance normally.
- The motor driver was allowed to cool, but behavior did not recover.
- Mechanical screws were checked and found intact.
- Attention shifted to the AS5600 magnets, sensor alignment, and encoder
  calibration.

---

## 12. Encoder diagnostic and recalibration work

### Original calibration references

The established calibration was:

```text
theta center raw count: 2832
theta direction: -1
alpha down raw count: 2924
alpha upright raw count: 876
```

The alpha references differ by exactly 2048 counts, or 180 degrees.

### Diagnostic package

The coupled calibration/monitor package is located at:

```text
Furuta Technical Archive/07_Graphs_and_Data/
System_Identification_and_RMSE/Furuta_Coupled_Validation_V2/
```

Important files include:

- `coupled.py`
- `config.json`
- `firmware/firmware.ino`

The diagnostic firmware identifies itself as `COUPLED_V3` and supports a
motor-disabled `STREAM` command.

### Initial blank monitor

- `python coupled.py monitor` printed only the header and no samples.
- The monitor silently ignored non-four-column firmware messages.
- A direct serial probe revealed:

```text
BEGIN,STREAM
STOP,ENCODER_ERROR
```

This proved that COM4 and command parsing worked, while an encoder I2C
transaction failed.

### TCA9548A reset wiring discovery

- The TCA9548A RST pin had been connected to GND.
- RST is active-low, so grounding it holds the multiplexer in reset.
- RST was removed from GND and tied high/to VCC as appropriate for the board.

### Dedicated diagnostic sketch

A temporary diagnostic sketch was created to test:

- TCA9548A at address `0x70`
- Theta AS5600 on TCA channel 0
- Alpha AS5600 on TCA channel 1
- AS5600 address `0x36`
- Raw counts
- Magnet-detected status

Initial diagnostic output showed:

```text
TCA9548A at 0x70: OK
TCA channel 0 - THETA: FAIL: no AS5600 response at 0x36
TCA channel 1 - ALPHA: OK, raw=2916, magnet=DETECTED
```

This isolated the fault to theta channel 0, its cable, power, sensor, or local
TCA channel connection. After reseating/checking the connection, both encoders
communicated again.

### Meaning of I2C addresses

- `0x70` is the TCA9548A I2C address.
- `0x36` is the fixed AS5600 I2C address.
- The two same-address AS5600 devices coexist because the TCA places them on
  separate channels.

### New raw readings

Stable stream samples later showed values such as:

```text
theta raw: 3427
alpha raw near downward position: 2905
PWM: 0
sample interval: approximately 10000 microseconds (100 Hz)
```

The new theta-center reading differed significantly from the old value:

```text
3427 - 2832 = 595 counts
595 * 360 / 4096 = approximately 52.29 degrees
```

The alpha upright position was physically checked and remained `876`. Because
upright stabilization is critical and 876 is exactly opposite the established
down reference 2924, alpha calibration was retained:

```text
876 + 2048 = 2924
```

The observed downward value 2905 is only 19 counts, or approximately 1.67
degrees, from the exact reference. It was treated as physical placement/settling
variation rather than a sensor-zero change.

### Final agreed calibration

```text
theta zero count: 3427
theta direction: -1 (unchanged)
alpha upright count: 876 (unchanged)
alpha down count: 2924 (unchanged)
direction/sign fields: unchanged
```

### Why retraining was not required

The SAC actor receives calibrated physical angles, not AS5600 raw counts.
Changing the raw-to-angle offset restores the observation coordinate expected
by the existing actor. Actor checkpoints therefore remained unchanged.

Retraining would only be indicated if the dynamics, observation definition,
sensor direction, delay structure, or noise characteristics materially changed.
It is not required for a corrected constant encoder offset.

### Calibration changes applied on 2026-11-09

- Current universal-guard Nano firmware updated from theta zero 2832 to 3427.
- Thirty deployable `config*.json` files under `01_RPi_Implementations` updated
  from theta zero 2832 to 3427.
- Alpha counts and all direction/sign values left unchanged.
- Actor/checkpoint files left unchanged.
- Historical CSV/JSON logs and simulation results left unchanged.
- All 30 edited JSON files were parsed and validated successfully.
- No deployable configuration retained theta zero 2832.

Pre-change backup:

```text
Furuta Technical Archive/10_Calibration_Backups/
2026-11-09_pre_theta3427/
```

Calibration change record:

```text
Furuta Technical Archive/10_Calibration_Backups/
CALIBRATION_CHANGE_2026-11-09.md
```

---

## 13. Hardware logging and file-transfer workflow

- Each commissioning/evaluation episode saves a CSV time-series log and a JSON
  metadata/configuration record.
- Some actor updates also create `.npz` and sidecar `.json` files.
- Exact filenames should always be listed on the RPi before issuing SCP commands.
- Windows Command Prompt, PowerShell, and Git Bash require different quoting
  conventions; paths containing `Neil Christian` and other spaces must be
  quoted correctly.
- SSH keys were discussed to avoid typing the RPi password for every transfer.
- Copying complete batches with filename patterns reduced repetitive transfers.
- Historical logs were organized into baseline, weighted/payload, deterministic,
  stochastic, and controller-specific folders.

---

## 14. Evaluation definitions discussed

### Swing-up time

Time from episode start until the pendulum first enters the defined upright
region.

### Swing-up success rate

Number of successful swing-ups divided by the number of valid evaluation
episodes under the same condition and protocol.

### Stabilization time

Time required after reaching upright to satisfy the defined stable-upright
criteria for the required persistence interval.

### Balance time

Accumulated or continuous time satisfying the final balance criteria, depending
on the analysis script's formal definition. The thesis must state the exact
implementation used.

### Stable at final sample

This analysis flag means the final logged sample met the stability thresholds.
It does not necessarily mean the entire preceding interval was stable. Visual
observation can appear good while a strict final-sample velocity or angle
threshold fails.

### Upright region

An approximately +/-10-degree upright region was discussed for certain metrics.
Final reporting must use the thresholds encoded in the analysis script and keep
them consistent across conditions.

---

## 15. Disturbance testing plan

- Manual hand pushes were considered but rejected as the primary method because
  force, duration, direction, and timing would be difficult to reproduce.
- A controlled pulse disturbance was preferred.
- The pulse protocol should specify PWM magnitude, sign, duration, application
  time, starting state, recovery criteria, and trial count.
- Disturbance tests should be deterministic policy evaluations and should not
  silently update the actor during final Objective 4 measurement.

---

## 16. Thesis archive and documentation work

The `Thesis 2026` archive was created to consolidate essential materials.

### Current principal archive structure

```text
Furuta Technical Archive/
  00_Project_Records/
  01_RPi_Implementations/
  02_Nano_Firmware_Current/
  03_Simulation_Training/
  04_Hardware_Logs/
  05_Circuit_and_Hardware_Documentation/
  06_Online_Learning_Code_and_Replay/
  07_Graphs_and_Data/
  08_Analysis_Scripts/
  09_Pre_V1_MuJoCo_and_Calibrations/
  10_Calibration_Backups/
```

### Materials requested for preservation

- V8 RPi implementation code and actors
- V11 RPi implementation code and actors
- Simulation logs and evaluation summaries
- Hardware CSV/JSON logs
- Current Arduino Nano firmware
- Circuit and hardware connection Markdown files
- Graphs and processed data
- Initial MuJoCo files
- Sensor calibrations
- Damping calibrations
- RMSE/system-identification results
- Replay-buffer/online-learning artifacts

### Thesis review work

The thesis paper, objectives, methodology, available evidence, missing data, and
Results and Discussion framing were reviewed. A separate PDF was produced for
the adviser letter and proposal revisions:

```text
C:/Users/Neil Christian/Documents/Codex/2026-09-03/i-w/output/pdf/
Furuta_Thesis_Revision_and_Adviser_Letter_Guide.pdf
```

The proposed adviser letter should explain:

- Reduction to one unweighted and one weighted hardware condition
- Separate condition-specific actors
- Revised framing of online adaptation
- Removal or revision of replay-retention claims if not implemented as one
  continual policy
- Hardware-informed simulation correction
- Final +/-170-degree guard
- Preservation of Objective 4
- Safety and reproducibility rationale

---

## 17. Key project decisions

1. Keep a **single SAC policy** within each controller; do not add a runtime
   hybrid swing-up/balance controller.
2. Use the Nano as an independent safety supervisor, not as a second controller.
3. Keep original V8 as the established unweighted hardware baseline.
4. Use V11 for the defined weighted condition unless later evidence invalidates
   it.
5. Do not assume V11 generalizes to unweighted operation or V8 to the payload.
6. Prefer reproducible pulse disturbance tests over manual pushes.
7. Separate stochastic adaptation/data collection from deterministic final
   evaluation.
8. Preserve historical logs and the calibration/configuration used to produce
   them.
9. Do not modify actor checkpoints for a raw encoder-zero correction.
10. Use theta zero 3427 for current deployment after the physical-center
    verification; retain alpha upright 876 and alpha down 2924.

---

## 18. Current status as of 2026-11-09

### Completed

- Original V8 swing-up and balance demonstrated on hardware.
- V9 and V10 simulation/deployment experiments completed; both rejected for
  final hardware use because of poor swing-up/stabilization behavior.
- Nominal and payload hardware episode batches collected for V8 online work.
- Automated episode-loop workflow developed and hardware-tested.
- V11 weighted delay-aware training and hardware deployment completed, with a
  successful visually stable balance run reported.
- Thesis technical archive assembled.
- Objectives/methodology revision strategy documented.
- Encoder/TCA fault isolated and corrected.
- New theta-center calibration applied to deployment code with backups.
- V12 step-45,000 exported to the deterministic NumPy actor format and packaged
  for staged RPi commissioning. Its exported actions matched the PyTorch actor
  with a maximum absolute error of approximately `2.82e-6`.
- Clean recalibrated V8, V11, and V12 deployment packages and SHA-256 manifests
  prepared, together with a Git Bash upload script.

### Not yet completed after the calibration change

- Upload the newly calibrated universal-guard firmware to the Nano.
- Transfer the desired updated V8 and V11 configurations/packages to the RPi.
- Run Nano/RPi self-test with motor PSU disconnected.
- Run at least five seconds of motor-disabled monitoring.
- Verify approximately 0 degrees theta at mechanical center.
- Verify approximately 0 degrees alpha upright and approximately 180 degrees
  alpha downward.
- Run the motor-off safety test.
- Restart staged powered commissioning at low PWM.
- Repeat deterministic unweighted V8 and weighted V11 evaluations using the
  finalized protocol and sufficient repetitions.
- Execute reproducible disturbance-pulse testing.
- Complete metric extraction, statistical tables, plots, and Results and
  Discussion writing.

---

## 19. Immediate safe next procedure

1. Keep the motor PSU disconnected.
2. Upload the updated universal-guard Nano firmware.
3. Transfer the intended updated V8 or V11 deployment configuration to the RPi.
4. Run controller self-test.
5. Run motor-disabled monitor mode for at least five seconds.
6. Confirm theta, alpha, velocities, PWM zero, and no encoder fault.
7. Run the motor-off safety test, including watchdog and theta cutoff checks.
8. Begin staged powered commissioning only after all checks pass.
9. Copy the resulting CSV and JSON logs to the corresponding archive folder.
10. Record the new calibration and controller version in every new trial's
    metadata.

---

## 20. Reproducibility warning

Old hardware logs were collected with theta zero count 2832. New hardware logs
will use theta zero count 3427. These datasets must not be mixed without keeping
their configuration metadata. The raw encoder values remain valuable, but angle
reconstruction must use the calibration associated with each trial.

The calibration update corrects the coordinate mapping; it does not retroactively
change the actor, training environment, historical metrics, or prior logs.
