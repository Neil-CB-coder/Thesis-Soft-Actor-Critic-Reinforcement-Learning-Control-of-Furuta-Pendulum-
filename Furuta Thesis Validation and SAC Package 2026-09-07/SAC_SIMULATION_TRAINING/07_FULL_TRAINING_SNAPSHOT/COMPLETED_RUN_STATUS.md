# Completed Full Training Run

Run: `full_validated_v2_20260907`
Status: completed normally at 500,000 environment steps on 2026-09-07.

Final deterministic evaluation (10 episodes):

- Swing-up success: 0.0%
- Mean balance time: 0.0 s
- Mean cumulative reward: -358.38925071957055
- Theta-limit activation rate: 0.0%
- Runtime errors: none (`errors.log` is empty)

Interpretation: this is a completed and reproducible baseline, but it did not meet
the swing-up or stabilization objective. The policy must not be transferred to
hardware as a successful controller. The reward/exploration behavior should be
diagnosed before starting the next named training configuration.

Contents include the final resumable checkpoint, final evaluation trajectories,
all evaluation summaries in `evaluation_history.csv`, episode history, console
log, configuration, final summary, and training plot. Intermediate checkpoints
were omitted because the original working run retains them and they would add
about 1.35 GB of redundant data.
