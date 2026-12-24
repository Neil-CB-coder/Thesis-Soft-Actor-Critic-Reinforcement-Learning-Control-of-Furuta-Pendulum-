# Payload hardware batch 04 — seeds 16–20

## Provenance

- Actor: accepted u000005
- Actor SHA-256: `596ECF134B8AC9E78BF0E92E6ADD87AFB1EF8E2651EE20F8C18008A9BBCC97C5`
- Payload: 50 g at 250 mm from the pendulum hinge
- Episode duration cap: 2.0 s
- Software theta limit: ±100 degrees
- All five episodes ended with a verified disarmed, PWM-zero, no-fault state

## Episode results

| Seed | Duration (s) | Theta range (deg) | Closest upright (deg) | Samples within ±20 deg | Action reversals | Termination |
|---:|---:|:---:|---:|---:|---:|:---|
| 16 | 1.072 | -66.36 to +102.13 | 74.09 | 0 | 6 | software theta limit |
| 17 | 1.052 | -69.61 to +101.07 | 70.93 | 0 | 10 | software theta limit |
| 18 | 1.744 | -100.37 to +99.40 | 22.76 | 0 | 10 | software theta limit |
| 19 | 1.072 | -72.86 to +102.83 | 68.20 | 0 | 8 | software theta limit |
| 20 | 1.614 | -100.46 to +93.96 | 15.73 | 10 | 11 | software theta limit |

Seed 20 supplied useful near-upright swing-up transitions, and seed 18 came
close to the ±20-degree region. None of the five episodes contained a state
that was simultaneously within ±20 degrees upright and beyond ±75 degrees
theta. The batch therefore improves swing-up coverage but does not yet provide
the missing high-theta stabilization correction data.

## Dataset validation

- Episodes: 5
- Transitions: 649
- Exact logged terminal observations: 5
- All arrays finite
- One seed 16 startup command was not applied by the Nano; the converter now
  records the actual next applied PWM for that transition
- Dataset SHA-256: `CDBDBDEA48C7B4AE47E237FEE2C8366C20DCF5024E75F7524350CE193C6EC580`

## Decision

Preserve this batch for continual replay. Do not update the actor from this
batch alone. Collect seeds 21–25 under the same accepted policy and safety
envelope, then reassess combined coverage before the next critic-first update.
