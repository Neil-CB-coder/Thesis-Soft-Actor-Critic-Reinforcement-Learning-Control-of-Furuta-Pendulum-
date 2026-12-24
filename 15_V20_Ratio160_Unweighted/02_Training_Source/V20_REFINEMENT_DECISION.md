# V20 refinement decision — 2026-11-21

## Objective

Refine the promising V18 tight-capture checkpoint at step 45,000 while
retaining a single SAC policy. The target behavior was stronger early
swing-up energy injection, centered low-jitter stabilization, and smooth
recovery when the pendulum begins to fall.

## Source checkpoint retained

`training_runs/v18_hardware_capture_refinement_tight_80k_20261119/checkpoints/step_000045000.pt`

## Changes evaluated

- Energy reward gated away from the upright region.
- Energy-progress reward for early swing-up injection.
- Separate first-capture bonus and capture-loss penalty.
- Centering, action-change, and outward-arm-motion costs near upright.
- Explicit clockwise and counterclockwise incipient-fall initializations.
- Conditional actor anchoring: strong outside ±15 degrees and softer inside.
- A second branch added near-upright observation-noise consistency training.
- No hybrid controller, PD controller, runtime action filter, or policy switch.

## Results

Both branches retained 100% simulated downward swing-up success and about
9.2 seconds of longest capture, but neither passed the full acceptance gate.

For the noise-robust branch, using the exact step-5,000 baseline and
step-10,000 candidate evaluation seeds:

| Metric (downward start) | V18 baseline | V20 candidate | Decision |
|---|---:|---:|---|
| Swing-up success | 100% | 100% | retained |
| Longest capture | 9.220 s | 9.226 s | unchanged |
| Centered balance time | 3.562 s | 0.720 s | worse |
| Near-upright PWM-delta RMS | 9.624 | 11.267 | worse |
| Near-upright alpha-dot RMS | 29.167 deg/s | 30.640 deg/s | worse |
| Near-upright theta-dot RMS | 29.162 deg/s | 34.386 deg/s | worse |
| Capture losses | 0 | 0 | retained |

The independent final-seed evaluation also retained 100% swing-up and zero
capture loss, but PWM-delta RMS was 14.116. This confirms that the candidate
did not reliably reduce jitter.

## Decision

Do **not** deploy or promote either V20 candidate. Keep the original V18
step-45,000 checkpoint as the unweighted reference. The rejected V20 runs are
preserved for thesis analysis and should not be mistaken for deployment
checkpoints.

## Recommended next experiment

Measure and compare the local action sensitivity of V18 and V11 around the
upright state, then use that evidence to design a short distillation target.
Do not continue the rejected V20 gradient direction for more steps: both
experiments show that small policy movement can preserve swing-up while
degrading centered stabilization and jitter.

## Follow-up experiments

### Local sensitivity comparison

V11 was compared with V18 over 20,000 near-upright states. Contrary to the
initial hypothesis, V11 was more sensitive to encoder-scale perturbations:
its combined action-delta RMS was 0.03776 versus 0.02170 for V18. The smoother
hardware behavior of V11 therefore cannot be explained by a less sensitive
static state-to-action map. Its explicit pending-command observations are a
more plausible structural difference.

### One-cycle delay-aware V18 branch

A sixth observation containing the pending one-cycle motor command was added.
The V18 input layer was extended with an exactly zero-initialized column, so
the initial policy was numerically identical to V18. After 5,000 actor-update
steps, this branch reduced downward PWM-delta RMS from 8.007 to 7.119, but
centered balance fell from 2.542 s to 0.330 s. Mean upright theta shifted from
-16.75 degrees to -25.30 degrees. The branch was rejected.

### Delay-aware centered branch

A narrowly gated centering constraint was added only for calm, upright,
displaced-arm samples. The branch retained 100% downward swing-up, zero
capture loss, and approximately 9.23 s capture. PWM-delta RMS improved from
8.596 to 6.978, but centered balance declined from 2.542 s to 1.814 s. Mean
upright theta shifted from -16.87 degrees to -19.51 degrees, with the final
two seconds averaging about -24.87 degrees. This branch was also rejected.

The follow-up evidence shows that delay awareness can reduce jitter, but the
present short SAC refinement still trades away centered stabilization. A
future attempt should explicitly reward inward corrective action or use a
carefully justified centered-action target during training; merely extending
these rejected runs is not recommended.
