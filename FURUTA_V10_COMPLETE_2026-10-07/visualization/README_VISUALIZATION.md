# V10 MuJoCo visualization

`v10_mujoco_demo.webp` is a 20 FPS render of the selected V10 checkpoint from a
saved successful downward-start evaluation seed. `v10_mujoco_contact_sheet.png`
shows four inspection frames from the same replay.

The initial condition includes the small randomized position and velocity
offsets used during training and deterministic evaluation. A mathematically
exact downward pose with every velocity exactly zero is a symmetry point and is
not representative of the evaluation distribution.

To launch the live viewer from the original workspace environment:

```powershell
python view_v10_policy.py
```

Close the visualization window to stop. The script loads the selected
240,000-step checkpoint from the V10 package.
