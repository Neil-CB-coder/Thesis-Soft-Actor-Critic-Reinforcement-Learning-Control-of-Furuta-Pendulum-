# V20 Ratio-1.60 Final Hardware Refinement Decision

Date: 2026-11-22

## Hardware evidence

The extracted pair `commissioning_20261121_232319.csv/json` is present and
complete. The run contains 998 samples over 10.010 seconds and ended normally
with `duration_complete`. Every sample has firmware fault 0 and the theta guard
did not activate.

The first capture within 30 degrees of upright occurred at 0.732 seconds. The
first entry within 10 degrees occurred at 0.812 seconds. The run accumulated
6.452 seconds inside the 30-degree capture region and 5.802 seconds inside the
10-degree upright region, but it left the capture region twice.

During samples within 10 degrees of upright, theta had a mean of -67.35 degrees,
a median of -69.21 degrees, and an RMSE of 75.62 degrees. Alpha RMSE was only
2.95 degrees, but alpha-dot RMS was 56.73 degrees per second. The controller
therefore reached upright accurately but did not center the rotary arm or hold
the pendulum with low velocity.

## Final refinement screens

Two hardware-informed single-actor refinements were tested. Neither added a
runtime controller, policy switch, or hybrid behavior.

1. Mean-layer-only centering calibration used measured upright states, mirrored
   states, and simulation preservation states. Gains from 0.05 through 0.65 all
   worsened hard-seed balance, theta RMSE, and PWM-delta RMS. The strongest
   versions also caused capture losses.
2. Internal theta-reference shifts of +2, +4, +6, and +8 degrees left the
   physical encoder zero and safety thresholds unchanged. All four preserved
   swing-up but reduced centered balance and increased jitter.

## Decision

No tested refinement was a safe improvement. V20 ratio-1.60 remains the retained
hardware candidate. Its deployment package and actor are unchanged. The failed
candidates remain simulation evidence only and must not replace the deployed
actor.

A consistent next improvement requires correcting the simulation-to-hardware
upright dynamics with multiple repeated ratio-1.60 hardware trajectories, then
retraining and qualifying against held-out hardware runs. One trajectory is
enough to diagnose the off-center equilibrium but not enough to establish a
reliable learned correction.
