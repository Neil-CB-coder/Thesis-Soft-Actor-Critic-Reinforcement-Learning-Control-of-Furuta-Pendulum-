# Stopped V3 Run

V3 was intentionally stopped after its 300,000-step checkpoint. At 275,000
steps, all ten deterministic downward-start evaluation episodes reached the
+/-155-degree hard theta limit. There were no runtime errors.

The longer gamma=0.998 horizon made the original -150 terminal penalty smaller
than the approximately -432 discounted cost of remaining downward for a full
episode. The run therefore learned early termination as a shortcut. Its config,
logs, episode/evaluation history, 275,000-step trajectories, training plot, and
300,000-step checkpoint are retained here as evidence. Do not deploy this policy.
