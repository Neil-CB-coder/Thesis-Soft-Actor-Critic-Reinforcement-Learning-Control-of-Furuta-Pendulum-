# V4 Paused Status

Paused intentionally at 25,000 / 600,000 environment steps after the scheduled
checkpoint and evaluation completed. No training processes remain and the error
log is empty.

Resume from the project directory with:

```powershell
.\.venv\Scripts\python.exe run.py sac-train -- --resume training_runs/full_curriculum_safety_v4_20260907/checkpoints/latest.pt
```

The checkpoint contains the actor, critics, target critics, optimizers, entropy
temperature, 25,000 replay transitions, counters, configuration, and random
states. Resume starts a fresh simulation episode while retaining the saved
learning state.

The 25,000-step downward-start evaluation had 0% swing-up success, 20% hard-limit
episode activation, 0.195% guard-zone sample activation, and no runtime errors.
This is an early evaluation and is not a final controller result.
