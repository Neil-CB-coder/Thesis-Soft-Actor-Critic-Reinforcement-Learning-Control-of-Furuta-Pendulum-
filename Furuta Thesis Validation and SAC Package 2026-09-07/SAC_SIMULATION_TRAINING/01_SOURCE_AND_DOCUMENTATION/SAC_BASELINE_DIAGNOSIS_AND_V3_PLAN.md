# SAC Baseline Diagnosis and V3 Plan

## Completed V2 baseline

The `full_validated_v2_20260907` run completed 500,000 environment steps
without runtime errors. Its final ten deterministic trials produced:

- 0% swing-up success;
- 0.0 s mean balance time;
- -358.3893 mean cumulative reward; and
- 0% theta-limit activation.

The final 10,000 trajectory samples show that the controller was active rather
than stuck in the PWM dead zone:

| Diagnostic | Measured result |
| --- | ---: |
| Closest approach to upright | 59.83 degrees |
| Mean absolute alpha error | 107.41 degrees |
| Maximum absolute theta | 76.25 degrees |
| Mean absolute requested action | 0.702 |
| Samples at `|action| >= 0.95` | 31.36% |
| Requests inside the directional PWM dead zones | 10.94% |
| Maximum absolute theta velocity | 291.63 degrees/s |
| Maximum absolute alpha velocity | 789.19 degrees/s |

The learned motion was repeatable across all ten trials: every trial approached
only about 60 degrees from upright. The controller therefore learned a
suboptimal partial-energy oscillation.

The mean reward decomposition was:

| Component | Mean reward per step |
| --- | ---: |
| Upright `cos(alpha)` term | -0.23150 |
| Theta penalty | -0.02065 |
| Theta-velocity penalty | -0.04701 |
| Alpha-velocity penalty | -0.05863 |
| Action penalty | -0.00059 |

The two velocity penalties cost about 0.106 reward per step during the learned
motion. At the same time, `gamma=0.99` at a 100 Hz control rate has an effective
horizon of roughly one second. A complete swing-up requires accepting transient
motion costs before the later upright reward, so this combination favors the
observed partial swing. Training also always reset near the downward position;
because the policy never reached upright, the replay buffer contained no direct
experience of stabilization.

## V3 changes

V3 keeps the frozen V2 MuJoCo plant, measured directional dead zones, one SAC
actor, four-state observation, 100 Hz control, +/-155-degree arm bound, and
-150 boundary penalty.

It changes the learning problem as follows:

1. `gamma` increases from 0.99 to 0.998. At 100 Hz this extends the approximate
   discounted horizon from one second to five seconds, allowing future upright
   reward to compensate for the transient swing-up motion.
2. Theta, theta-velocity, and alpha-velocity weights change from
   `0.05/0.005/0.001` to `0.02/0.001/0.0002`. The hard safety bound remains
   unchanged, while necessary energy injection receives a smaller transient
   penalty. The action weight remains 0.001 because the baseline action penalty
   was already negligible.
3. One policy trains from a reset curriculum. Early episodes emphasize upright
   and uniformly sampled alpha states so the replay buffer includes stabilization
   and recovery experience. Later episodes emphasize the physical downward start.
4. Every scheduled and final evaluation is forced to the original 170-190 degree
   downward-start distribution. Curriculum starts therefore cannot inflate the
   reported swing-up result.

This curriculum changes where episodes begin; it does not switch controllers.
The same actor selects every action for swing-up, recovery, and stabilization.

## V3 training parameters

| Parameter | V3 value | Reason |
| --- | ---: | --- |
| Total steps | 600,000 | Adds a final 240,000-step phase dominated by downward starts. |
| Replay capacity | 300,000 | Keeps diverse curriculum experience while bounding checkpoint size. |
| Warm-up | 20,000 steps | Collects examples from all early-stage reset modes before relying on the actor. |
| Update start | 10,000 steps | Begins fitting while the remainder of random warm-up continues to add coverage. |
| Batch size | 256 | Retains the stable baseline batch size. |
| Updates per step | 1 | Keeps the established data-to-gradient ratio. |
| Evaluation/checkpoint interval | 25,000 steps | Preserves direct comparison with the V2 baseline. |
| Evaluation episodes | 10 | Matches the research evaluation count. |

V3 is still an experiment. It is successful only if downward-start deterministic
evaluation demonstrates swing-up and sustained balance without unacceptable
safety-envelope activation.

## V3 stopped result and V4 safety correction

V3 was stopped after its 300,000-step checkpoint. At 275,000 steps, all ten
downward-start evaluation episodes reached the hard theta limit. The longer
discount horizon exposed a numerical incentive in the original safety penalty:

```text
sum(gamma^t for t=0..999), gamma=0.998 = 432.47
```

Remaining downward for a complete episode can therefore have a discounted
return near -432 before motion costs. An immediate -150 boundary penalty was
less costly, so early termination became a learnable shortcut.

V4 starts from a fresh replay buffer and policy. It preserves the V3 curriculum
and motion-weight changes, but raises the terminal boundary penalty to 750. This
exceeds the approximately 432-unit discounted downward baseline with margin for
transient motion costs. V4 also introduces a soft theta guard at +/-130 degrees:

```text
guard penalty = 2 * ((|theta| - 130 deg) / 25 deg)^2
```

The guard penalty is zero inside +/-130 degrees and grows smoothly toward the
hard +/-155-degree limit. Evaluation now reports guard activation by sample,
guard activation by episode, and maximum theta, in addition to hard-limit
termination rate. This makes safety behavior measurable before hardware use.
