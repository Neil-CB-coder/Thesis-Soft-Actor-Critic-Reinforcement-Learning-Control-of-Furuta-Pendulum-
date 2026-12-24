# Validation workflow bundles

1. `alpha/`: alpha free-decay identification and saved-data refinement.
2. `theta/`: theta damping and effective torque-gain identification with the pendulum secured.
3. `coupled/`: validation with both joints free, using fixed identified parameters.

Each bundle keeps its own models, mesh assets, working results and applicable firmware. The parent `run.py` provides stable entry points. See the project README and the existing theta/coupled instructions for hardware setup and output behavior.
