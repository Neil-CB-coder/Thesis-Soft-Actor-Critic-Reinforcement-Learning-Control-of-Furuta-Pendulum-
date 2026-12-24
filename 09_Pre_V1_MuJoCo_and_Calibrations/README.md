# Pre-V1 MuJoCo Model and Calibration Archive

This folder preserves the model-development and hardware-calibration evidence
created before the SAC version sequence began. These are historical artifacts,
not current V8/V11 deployment files.

## Folder map

### 01_Earliest_MuJoCo_Source

- `furuta.xml` is the earliest located MuJoCo model file (dated 2026-08-08).
- `meshes/` contains the matching base, rotating-arm, and pendulum STL files.

This captures the initial simulation geometry. Later system-identification
models should not be mistaken for this earliest source.

### 02_Initial_Coupled_System_Identification

This is the first coupled identification/validation package located in the
workspace (2026-09-02 to 2026-09-03). It includes:

- the initial two-free-joint MuJoCo model and meshes;
- encoder-calibration and hardware collection firmware/code;
- preserved legacy and synthetic identification data;
- fitted candidate XML/parameter files;
- identification and holdout plots, CSV traces, and RMSE reports.

The package README explicitly labels its starting and fitted models as
candidates rather than final validated plants. That status is preserved.

### 03_Sensor_and_Encoder_Calibration

This contains the motor-off sensor checks and powered direction diagnostics:

- theta zero count 2832 and theta direction -1;
- alpha upright count 876 and downward count 2924;
- confirmation that theta is positive counterclockwise when viewed from above;
- confirmation that alpha is positive clockwise from the stated front view;
- positive, negative, and reversed pulse raw data, metadata, diagnostics, and
  plots;
- angle-convention reference images.

These records document the sign and zero conventions used by later models and
controllers. Manual placement observations were not treated as independent
precision calibration instruments.

### 04_Damping_Friction_and_Delay_Calibration

This preserves the pre-V1 parameter-development path:

- early viscous-damping and Coulomb-friction profile tests;
- direction and pulse-delay investigations;
- asymmetric gain, dead-zone, restoring-stiffness, and friction fits;
- actuator-map development;
- the frozen spring-friction MuJoCo candidate and independent final-validation
  evidence.

The final V2 validation reported a pass on the previously unseen hardware
trajectory, with 1.554 deg theta RMSE and 0.953 deg alpha RMSE. The validated
plant consists of the XML together with its companion actuator map; the XML by
itself does not implement the direction-dependent dead-zone transformation.

Build caches, downloaded Python/serial dependencies, compiled bytecode, and
executables were excluded. Source, configs, firmware, raw/calibrated data,
plots, fitted parameters, and validation reports were retained.

### 05_Mesh_Inertia_Sensitivity

This is the rejected uniform-density STL inertia sensitivity study. It is kept
because it records a tested modeling alternative and the reason it was not
adopted. Its `RESULT.md` states that the mesh-derived inertia model performed
worse on the reversed-pulse challenge.

## Provenance

The files were copied without modifying their scientific contents from:

- `thesis_integration_stage/`
- `work/verification-package/`
- `outputs/Furuta_direction_diagnostics_2026-09-04/`
- `outputs/Furuta_Coupled_Validation_V2/`
- `outputs/Furuta_Delay_Sweep/`
- `outputs/Mesh_inertia_sensitivity_2026-09-04/`
- the associated root-level September 4 calibration summaries in `outputs/`

Use the archive-wide SHA-256 manifest to verify copied files.
