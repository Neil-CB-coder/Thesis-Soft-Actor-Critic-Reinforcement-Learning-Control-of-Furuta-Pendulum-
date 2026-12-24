# Validated Coupled Model V2

`furuta_validated_v2.xml` is the frozen spring-friction MuJoCo model that passed
two independent coupled hardware validations on 2026-09-06. Its companion
`furuta_validated_v2_actuator_map.json` contains the measured asymmetric PWM
dead zones. Load both through `FurutaEnv.validated()`.

The policy command is normalized PWM in `[-1, 1]`. For command `u`, the
environment applies:

- positive: `max((255*u - 48.8) / (255 - 48.8), 0)`
- negative: `min((255*u + 58.66) / (255 - 58.66), 0)`

The mapped positive and negative values drive separate MuJoCo motors whose gear
values are the identified directional torque gains.

Frozen SHA-256 hashes:

- XML: `d7a6699190d95622931ad5909d21fc16ab184cc1fed7a5aee2999a55eba8493d`
- actuator map: `b5fb81c6be06ec7be2e55c52973b05aa212f068acdfc868c1a5607c82d98601d`

The complete development data, firmware, predictions, raw validation data,
plots, and assessments are in `THESIS/Experiment Archive/Coupled Validation
2026-09-06`.
