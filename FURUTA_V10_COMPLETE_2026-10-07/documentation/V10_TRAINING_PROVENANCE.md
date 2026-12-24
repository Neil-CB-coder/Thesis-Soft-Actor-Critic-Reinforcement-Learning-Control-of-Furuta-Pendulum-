# V9 training with V8 dynamics and a centered 170-degree envelope

The new run uses the V8 dynamics that produced the hardware-proven step-260000
actor. The MuJoCo XML and actuator map are byte-for-byte copies from the V8
package. The task objective is corrected so off-center balancing is no longer
classified as stable.

## Training decision

- Start a fresh SAC agent. The failed V9 actor is not used for initialization.
- Train for at most 270000 steps.
- Save and evaluate every 10000 steps.
- Treat step 260000 as a candidate, not an automatic winner.
- Keep one five-state SAC policy and one continuous action output.
- Terminate simulation at +/-170 degrees theta and apply a quadratic soft-guard
  penalty beyond +/-140 degrees.
- Award stabilization only while theta is within +/-15 degrees and theta speed
  is below 30 degrees/s, in addition to the pendulum stability conditions.
- Apply a continuous theta-centering penalty near the upright position.

## Hardware-log use

`hardware_logs/v9_hardware_failure_20261006_154342.csv` is a rejection and
calibration trace. It is not imported as a successful demonstration. A candidate
must improve on the failed trace by reaching the upright region without the
large positive-to-negative theta sweep that reached the 80-degree host cutoff.

The proven V8 run is the comparison baseline:

- V8 reached within 5 degrees of upright at about 0.84 seconds on hardware.
- V8 stayed within 76.82 degrees theta during the four-second run.
- Failed V9 never reached within 5 degrees and stopped at the 80-degree limit.

## Checkpoint selection

A deployment candidate must pass downward, upright, and middle simulation
evaluations, remain within the simulated theta envelope, and choose the
hardware-supported negative initial swing direction for the recorded downward
start. Hardware commissioning remains staged and begins with the 80-degree host
cutoff.
