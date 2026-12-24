# Furuta Thesis Technical Archive

Created on 2026-11-03 as a curated, non-destructive copy of the essential
software, firmware, experiment logs, and analysis artifacts used in the thesis.

## Folder map

- `01_RPi_Implementations`: the deployed V8, V8 online-learning, and V11 Pi
  code, plus the explicitly uncommissioned V8 delay-aware 400k RPi candidate.
- `02_Nano_Firmware_Current`: the policy-neutral Nano firmware currently installed.
- `03_Simulation_Training`: reproducible V8 and V11 simulation code, selected
  checkpoints, configurations, and compact training/evaluation logs.
- `04_Hardware_Logs`: copied V8 commissioning/monitor logs and online-learning
  hardware episodes. V11 logs must be added after retrieval from the Pi.
- `05_Circuit_and_Hardware_Documentation`: wiring, BOM, board, and commissioning notes.
- `06_Online_Learning_Code_and_Replay`: V8 online-adaptation code, replay datasets,
  reports, and fitted-model inputs.
- `07_Graphs_and_Data`: graphs and supporting data, kept separately as requested.
- `08_Analysis_Scripts`: scripts used to generate comparisons and summaries.
- `09_Pre_V1_MuJoCo_and_Calibrations`: the earliest located MuJoCo source,
  initial coupled identification package, encoder/direction calibration,
  damping/friction/delay calibration, and rejected mesh-inertia study.

## Controller selection

- V8 step 260,000 is the validated unloaded controller.
- V11 step 240,000 is the selected delay-aware controller for the 50 g payload
  mounted 250 mm from the pendulum hinge.
- `03_Simulation_Training/V8_Delay_Aware_Unweighted_400k` contains the selected
  400,000-step no-payload delay-aware simulation experiment. It achieved 100%
  swing-up, 2.523 s mean swing-up time, 7.129 s mean balance time, and no guard
  or theta-limit activations in its independent final evaluation. A matching
  seven-input RPi package is preserved under
  `01_RPi_Implementations/V8_Delay_Aware_Unweighted_400k_Candidate`, but it is
  still uncommissioned and is not a validated replacement for original V8.
- The current Nano firmware is shared by V8 and V11. The Pi selects the policy
  and its tighter software theta limit; the Nano independently stops at 170 degrees.

## Reproducibility notes

Large redundant checkpoint ladders and most per-timestep evaluation CSVs were
not copied when a selected checkpoint, episode-level log, and summary already
preserved the result. The V8 delay-aware branch additionally retains the full
selected 400,000-step evaluation traces for later jitter analysis.
`FILE_MANIFEST_SHA256.csv` records hashes for the archive.

