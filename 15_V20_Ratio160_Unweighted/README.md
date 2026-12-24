# V20 Ratio-1.60 Unweighted Archive

Archive established on 2026-11-23 as the authoritative local base for V20 thesis work.

## Authoritative V20 package

The go-to controller is:

`05_Upright_Excitation_and_Delay/HARDWARE_DEPLOYMENT_V20_UPRIGHT_EXCITATION/`

This single package contains the final V20 ratio-1.60 actor and supports two modes:

- `--mode policy`: ordinary deterministic evaluation with no injected pulses.
- `--mode upright-excitation`: controlled delay/replay-data experiment.

The original `HARDWARE_DEPLOYMENT_V20_RATIO160` package remains archived under
`01_Final_Hardware_Deployment/` as a validated reference, but it is no longer
the primary operating package.

## Final controller

- Controller: V20-RATIO160
- Actor: `actor_v20_ratio160.npz`
- Checkpoint step: 5000
- Observation: six elements with one pending-command state
- Confirmed command transport delay: one 100 Hz control step
- Theta zero count: 2424
- Alpha downward count: 2928
- Alpha upright count: 854
- Software theta limit: +/-155 degrees
- Firmware theta cutoff: +/-170 degrees

## Directory map

- `01_Final_Hardware_Deployment/`: original validated V20 deployment retained as a reference.
- `02_Training_Source/`: SAC implementation, V20 training and qualification utilities, configurations, MuJoCo model, and meshes.
- `03_Training_and_Qualification/`: final training lineage, source checkpoint, qualification evidence, and later hardware-replay refinement experiment.
- `04_Hardware_Replay/`: retained V20 hardware replay dataset and manifest.
- `05_Upright_Excitation_and_Delay/`: authoritative V20 controller, final actor, policy and excitation modes, hardware traces, and delay-analysis report.
- `SHA256_MANIFEST.csv`: integrity hashes for archived files.

## Current data-collection status

- Six ordinary deterministic V20 unweighted trials already exist in the reference deployment archive.
- The upright-excitation run is diagnostic and is not counted as a deterministic evaluation trial.
- Four additional deterministic V20 trials are required to complete the ten-run unweighted baseline.
- New trials must use the authoritative package in `--mode policy`.
- Future authoritative V20 CSV/JSON pairs should be copied into:
  `05_Upright_Excitation_and_Delay/HARDWARE_DEPLOYMENT_V20_UPRIGHT_EXCITATION/hardware_logs/deterministic_baseline/`

The original Codex workspace files remain as backups; this Thesis archive is the working base for subsequent analysis and reporting.
