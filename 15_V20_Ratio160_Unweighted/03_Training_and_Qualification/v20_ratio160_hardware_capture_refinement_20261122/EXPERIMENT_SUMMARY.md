# V20 Ratio-1.60 Hardware-Informed Refinement

Date: 2026-11-22

## Purpose

Use five unweighted hardware commissioning episodes to improve the consistency
of centered capture without changing the single-policy SAC architecture or the
Nano safety firmware.

## Hardware evidence

- Clean reference: `commissioning_20261122_132820`
- Failure evidence: `132647`, `132745`, `132940`, and `133035`
- The clean reference held the strict centered state for 8.232 s with zero
  capture loss.
- The other four episodes showed negative arm drift and one to three capture
  losses.

The six-state replay dataset contains 7,660 transitions. The clean episode is
represented four times. Failure episodes retain only the region beginning 20
samples before first upright capture, protecting the original swing-up policy
from imitation of unsuccessful behavior.

## Conservative continued learning

- Source and immutable anchor: `best_observed_ratio_160.pt`
- Critic-only phase: steps 1-5,000
- Actor updates: steps 5,001-15,000, every 8 environment steps
- Actor learning rate: 2e-7
- Swing anchor weight: 200
- Upright anchor weight: 10
- SAC actor weight: 0.004

All trained checkpoints retained 100% swing-up, zero capture loss, and no theta
guard/limit activations in the matched hard-seed screen. However, no checkpoint
met the 8 s balance and 8 PWM-delta RMS qualification gates.

| Candidate | Balance within strict +/-30 deg (s) | PWM-delta RMS | Upright theta RMSE (deg) |
|---|---:|---:|---:|
| Ratio-1.60 anchor | 7.168 | 9.836 | 35.34 |
| Step 7,500 | 5.904 | 13.393 | 43.35 |
| Step 10,000 | 7.060 | 10.792 | 36.40 |
| Step 12,500 | 7.052 | 11.674 | 34.41 |
| Step 15,000 | 5.238 | 14.439 | 47.94 |

## Controlled sign check

Because a previous negative-sign center correction increased negative drift,
five very small positive-sign mean-head corrections were also screened. The
hardware action change ranged from 0.0007 to 0.0056 RMS. Every candidate still
reduced balance time and increased jitter; none qualified.

## Decision

The ratio-1.60 checkpoint remains the best validated checkpoint. No actor from
this experiment is approved for Raspberry Pi deployment. The negative result
indicates that a static theta correction or reward-only replay update is not a
reliable solution to the hardware capture-basin variability. The retained next
step is to improve the local plant/delay representation or collect deliberately
excited upright hardware transitions before another SAC update.
