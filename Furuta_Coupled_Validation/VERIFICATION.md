# Software verification

Verified offline on 2026-09-03 using Python 3.12 and the exact packages in requirements-tested.txt:

- MuJoCo loaded the XML with its supplied meshes and both joints free.
- Actual MuJoCo COM transforms confirmed raw alpha 0 is down, pi is up, and positive raw alpha is opposite to clockwise when viewed from the pendulum toward the motor.
- Raw-count conversion confirmed theta zero 2832 and the negative theta sign, including the alpha down reference and sign conversion.
- Simulation arrived at the requested sample timestamps without timestep overshoot.
- Two synthetic trials generated with K_tau=0.12 and b_theta=0.018 were fitted from three different initial guesses. All converged and recovered the known parameters within 1% (in this test, substantially closer).
- The exported candidate XML compiled, and a third synthetic trial was evaluated successfully.
- The validation command rejected a fitting trial used as its holdout.

These tests verify software consistency. Synthetic recovery is not evidence that this model matches the physical plant.

No serial port was opened, no firmware was uploaded, and no motor was operated. The Arduino sketch has not been compiled in Arduino IDE or verified on the Nano. Real encoder calibration and real-data parameter estimation are pending. Firmware pin assignments and sensor addresses retain the original project values.

Use requirements-tested.txt for the exact tested dependency versions, or requirements.txt for the supported version ranges. Test dependencies were installed separately in the Codex workspace, not into your existing Python environment.
