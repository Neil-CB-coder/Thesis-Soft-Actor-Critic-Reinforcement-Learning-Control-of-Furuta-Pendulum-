# V6 hardware-supported SAC project

This project trains one SAC actor for swing-up, recovery, and stabilization.
It preserves the measured directional PWM dead zones and the asymmetric drive.

## Plant update

Four high-speed hardware trials (P120, N120, P160, and N140) support the
following candidate changes relative to the frozen V2 model:

- motor torque gear: 1.05 times V2;
- theta damping: 0.80 times V2;
- alpha damping: unchanged because the pulse fit could not identify it
  reliably.

The candidate is `models/furuta_hardware_supported_v3.xml`. The frozen V2 XML
is retained beside it. The corrected open-loop feasibility search reached
within 0.68 degrees of upright with a maximum absolute theta of 111.33 degrees.

## Training objective and safety

- One policy handles swing-up and stabilization; the curriculum changes reset
  states and does not switch controllers.
- Deterministic primary evaluation always starts with the pendulum downward.
- The hard simulated theta limit is +/-155 degrees with a 750 reward penalty.
- A soft theta guard begins at +/-130 degrees and its sample and episode rates
  are logged.
- The observation uses sin(alpha) and cos(alpha) so the pendulum angle is
  periodic.
- The energy reward uses the pendulum hinge inertia and gravity energy derived
  from the XML.

## Run order

Use the existing project Python environment:

```powershell
& 'C:\Users\Neil Christian\Desktop\Thesis\FurutaSimulation\.venv\Scripts\python.exe' train_sac.py --config configs\sac_v6_hardware_smoke.json --output training_runs\v6_hardware_smoke_20260913
```

Only after the smoke test completes without non-finite values or artifact
errors, run the 120,000-step diagnostic:

```powershell
& 'C:\Users\Neil Christian\Desktop\Thesis\FurutaSimulation\.venv\Scripts\python.exe' train_sac.py --config configs\sac_v6_hardware_diagnostic.json --output training_runs\v6_hardware_diagnostic_20260913
```

The alpha-damping uncertainty will be handled in a later robustness run after
the nominal candidate first demonstrates downward-start learning.
