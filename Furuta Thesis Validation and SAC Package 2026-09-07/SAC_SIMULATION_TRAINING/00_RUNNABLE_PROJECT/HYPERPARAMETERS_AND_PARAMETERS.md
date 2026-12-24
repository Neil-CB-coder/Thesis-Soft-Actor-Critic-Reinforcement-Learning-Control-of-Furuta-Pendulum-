# SAC Hyperparameters and Model Parameters

This register describes the values used by the active full simulation-training run
from `configs/sac_validated_v2.json`. Values are grouped by origin so measured
plant parameters are not confused with SAC tuning choices.

## 1. Validated physical model

These values came from measurement, identification, or the frozen V2 coupled
validation. They are treated as plant parameters rather than SAC hyperparameters.

| Parameter | Value | Why this value is used |
| --- | ---: | --- |
| MuJoCo physics step | 0.002 s | The timestep used by the validated V2 model and the validation replay. |
| Gravity | `[0, 0, -9.81]` m/s² | Standard local gravitational model used throughout validation. |
| Arm mass | 0.280400 kg | Measured/identified arm assembly value in the frozen XML. |
| Arm center of mass | 0.090000 m from its joint on the model x-axis | Frozen identified arm center of mass. |
| Arm principal inertia | `[0.000001000, 0.002245537, 0.002245537]` kg·m² | Frozen identified arm inertia used in the successful coupled trials. |
| Pendulum mass | 0.020000 kg | Measured pendulum/link value in the frozen XML. |
| Pendulum center of mass | 0.147000 m below its pivot | Frozen physical center-of-mass value. |
| Pendulum principal inertia | `[0.000144060, 0.000144060, 0.000000100]` kg·m² | Frozen pendulum inertia used in validation. |
| Pendulum pivot position | `[0.245000, 0.0000969, 0.4060917]` m | Measured model placement relative to the rotating-arm body. |
| Arm damping | 0.04710778682425144 N·m·s/rad | Identified theta-joint viscous damping. |
| Arm stiffness | 0.013106442004180584 N·m/rad | Identified restoring/cable effect needed to reproduce the hardware trajectory. |
| Arm friction loss | 0.0016823806751752512 N·m | Identified Coulomb-like joint friction in the V2 model. |
| Pendulum damping | 0.001543 N·m·s/rad | Selected from the alpha free-decay experiment. |
| Positive actuator gain | 0.3208941854025745 N·m at full positive control | Positive-direction torque fit from the actuator/coupled experiments. |
| Negative actuator gain magnitude | 0.3614549118199499 N·m at full negative control | Separate negative-direction fit captures the measured drive asymmetry. |
| Positive PWM dead zone | 48.8 counts out of 255 | Measured threshold below which positive commands did not produce useful motion. |
| Negative PWM dead zone | 58.66 counts out of 255 | Measured negative-direction threshold; kept separate because the drive is asymmetric. |

The STL files define the remaining link geometry. They are kept with the XML
instead of being restated as scalar training parameters.

## 2. Hardware angle conventions retained from validation

These values are not consumed by offline MuJoCo training, but they define the
hardware state that the later deployment interface must reproduce.

| Parameter | Value | Why this value is used |
| --- | ---: | --- |
| Theta encoder zero count | 2832 | Measured count with the arm at its centered zero position. |
| Theta direction | -1.0 | Makes the encoder sign agree with the chosen model/theta-positive convention. |
| Alpha encoder zero count | 876 | Measured count with the pendulum upright. |
| Alpha direction | +1.0 | Makes clockwise alpha positive in the agreed front view. |
| Alpha zero | 0° upright | Thesis and reward convention. |
| Alpha downward position | approximately ±180° | Physical lower equilibrium under the same convention. |

The absolute counts should only be changed after a deliberate encoder
recalibration. They are not SAC learning rates or reward parameters.

## 3. Environment and safety parameters used by the full run

| Parameter | Value | Why this value is used |
| --- | ---: | --- |
| Policy/control interval | 0.010 s (100 Hz) | Five physics steps per action provide finer integration while matching a practical real-time controller rate. |
| Frame skip | 5 | Produces the 0.010-second policy interval from the 0.002-second physics step. |
| Episode duration | 10.0 s | Retains the established development episode and provides enough time for swing-up plus stabilization. |
| Steps per complete episode | 1,000 | Derived from 10.0 s / 0.010 s. |
| Arm travel limit | ±155° | Matches the proposal's approximately 310° prototype mechanical envelope. |
| Arm-bound terminal penalty | -150 reward units | With `gamma=0.99`, this makes deliberate early termination worse than remaining near the downward equilibrium. |
| Upright-zone threshold | `|alpha| <= 10°` | Proposal definition for first swing-up entry. |
| Stable velocity threshold | `|alpha_dot| <= 20°/s` | Proposal definition used together with the upright zone for balance/stabilization. |
| Initial theta | uniform from -10° to +10° | Adds small home-position variation without starting near the travel bound. |
| Initial alpha | uniform from 170° to 190° | Starts near the natural downward equilibrium while varying which side of 180° is sampled. |
| Initial theta velocity | uniform from -5°/s to +5°/s | Represents small initial motion and improves robustness. |
| Initial alpha velocity | uniform from -5°/s to +5°/s | Prevents training from assuming a perfectly motionless release. |
| Observation | `[theta, alpha, theta_dot, alpha_dot]` | Exactly the four-state SAC input specified in the methodology. |
| Observation units | radians and radians/s | Consistent with MuJoCo and avoids repeated unit conversion inside the policy. |
| Alpha representation | continuous relative to upright | Matches the continuous angle reconstruction used during validation and preserves direction through encoder wrap crossings. |
| Policy action range | `[-1, +1]` | Dimensionless normalized command that maps cleanly to signed hardware PWM. |
| Requested PWM range | `[-255, +255]` | Full signed command range used by the measured dead-zone map. |
| Positive actuator control range | `[0, 1]` | XML control range for the positive motor actuator. |
| Negative actuator control range | `[-1, 0]` | XML control range for the negative motor actuator. |
| Simulation safety measure | theta-limit activation/termination rate | Directly records how often the current simulated policy reaches the mechanical arm boundary. |

The current simulation safety implementation measures and terminates arm-bound
events. The later hardware supervisor still needs commissioned velocity bounds,
guard-band directional clipping, command timeout, zero-torque fallback, and
microcontroller-side activation/violation logs.

## 4. Reward parameters

The active reward keeps the proposal's single-policy form:

```text
r = w1*cos(alpha)
    - w2*theta^2
    - w3*theta_dot^2
    - w4*alpha_dot^2
    - w5*u^2
```

| Weight | Value | Why this value is used |
| --- | ---: | --- |
| `w1`, upright term | 1.000 | Keeps upright swing-up and balance as the dominant objective. |
| `w2`, arm-angle penalty | 0.050 | Encourages return toward theta zero and discourages large travel without overwhelming the upright objective. |
| `w3`, arm-speed penalty | 0.005 | Reduces violent arm motion while still permitting energy injection for swing-up. |
| `w4`, pendulum-speed penalty | 0.001 | Rewards settling near upright but remains small enough to allow a fast swing. |
| `w5`, action-effort penalty | 0.001 | Discourages needless PWM use without making the measured motor dead zones impossible to cross. |

These weights are documented initial engineering choices. They were not obtained
from the physical-identification fit. They should be changed only as a complete
named configuration after examining training and deterministic evaluation logs.

## 5. Actor, critic, and SAC hyperparameters

| Hyperparameter | Value | Why this value is used |
| --- | ---: | --- |
| State dimension | 4 | Theta, alpha, and their two angular velocities. |
| Action dimension | 1 | The system has one driven rotary-arm motor command. |
| Hidden layers | 2 per network | Standard compact multilayer-perceptron depth for a four-state continuous-control problem. |
| Hidden units | 256 per layer | Common SAC capacity that is large enough for nonlinear coupling and still inexpensive on CPU. |
| Hidden activation | ReLU | Stable, simple default for SAC multilayer perceptrons. |
| Actor distribution | Diagonal Gaussian followed by `tanh` | Supports reparameterized continuous exploration while enforcing the action bounds. |
| Actor log-standard-deviation bounds | `[-20, 2]` | Standard numerical guard against vanishing or explosive Gaussian variance. |
| Critic count | 2 | Twin critics reduce positive value-estimation bias. |
| Target critic count | 2 | Slowly moving targets stabilize the Bellman updates. |
| Actor learning rate | 0.0003 | Standard SAC starting value with Adam. |
| Critic learning rate | 0.0003 | Keeps actor and critic update scales consistent for the first controlled run. |
| Entropy-temperature learning rate | 0.0003 | Standard automatic-temperature update rate. |
| Discount factor `gamma` | 0.99 | Values behavior over the multi-second episode while keeping Bellman targets well conditioned. |
| Target smoothing `tau` | 0.005 | Standard slow Polyak update for stable target critics. |
| Target entropy | -1.0 | SAC convention of negative action dimension for one continuous action. |
| Initial entropy temperature | 1.0 (`log_alpha=0`) | Neutral automatic-tuning initialization that begins with substantial exploration. |
| Optimizer | Adam | Standard SAC optimizer for actor, critics, and temperature. |
| Adam beta values | `(0.9, 0.999)` | PyTorch Adam defaults; no evidence yet justifies changing momentum behavior. |
| Adam epsilon | `1e-8` | PyTorch default for numerical stability. |
| Weight decay | 0 | No regularization penalty is introduced beyond the control/reward design. |
| Critic target | minimum of the two target critics | Reduces overestimation bias. |
| Target update frequency | every SAC update | Conventional continuous Polyak updating. |
| Policy update frequency | every SAC update | Standard SAC; no delayed actor update is currently used. |
| Reward normalization | none | Keeps logged reward identical to the thesis equation. |
| Observation normalization | none | The first run preserves physical state values directly; normalization can be tested later as a named change. |

## 6. Full-run training schedule

| Hyperparameter | Value | Why this value is used |
| --- | ---: | --- |
| Random seed | 20260907 | Date-based fixed seed makes the run repeatable and identifiable. |
| Total environment steps | 500,000 | Provides 500 full ten-second episode equivalents, enough for an initial single-policy learning assessment. |
| Replay capacity | 250,000 transitions | Retains a long and diverse recent history without excessive checkpoint size. |
| Mini-batch size | 256 | Standard stable SAC batch size that runs efficiently on the available CPU. |
| Random warm-up | 10,000 steps | Populates the replay buffer with diverse actuator/state transitions before relying on an untrained actor. |
| Update start | step 10,000 | Begins learning once the warm-up data exists. |
| Updates per environment step | 1 | Balanced baseline between data collection and computation. |
| Replay sampling | uniform, without replacement within a batch | Baseline off-policy sampling with no unvalidated priority scheme. |
| True terminal handling | arm-bound termination stops bootstrap | The bound represents an invalid/safety-ending state. |
| Time-limit handling | truncation continues bootstrap | A time limit is not a physical terminal state. |
| Evaluation interval | 25,000 steps | Gives 20 learning checkpoints across the 500,000-step run. |
| Evaluation trials | 10 | Matches the proposal's required independent repetition count. |
| Evaluation action | deterministic actor mean | Measures learned policy performance without exploration noise. |
| Checkpoint interval | 25,000 steps | Aligns a resumable model/replay snapshot with each scheduled evaluation. |
| Console log interval | 1,000 steps | Frequent enough to detect divergence without excessive output. |
| Compute device | automatic; CPU for the active run | CUDA is used if available; the installed PyTorch environment reported CPU. |

Checkpoints store all actor/critic/target parameters, optimizer states, automatic
temperature, replay transitions, counters, configuration, and random states.

## 7. Smoke-test-only schedule

These values verify the pipeline and are not used to judge control performance.

| Hyperparameter | Smoke value | Why it differs from the full run |
| --- | ---: | --- |
| Total steps | 1,200 | Finishes quickly while exercising collection and updates. |
| Replay capacity | 5,000 | More than sufficient for a 1,200-step test. |
| Batch size | 64 | Permits updates after a short warm-up. |
| Warm-up/update start | 200 steps | Reaches gradient updates quickly. |
| Evaluation interval | 600 steps | Exercises intermediate and final evaluation output. |
| Evaluation trials | 3 | Checks aggregation and files quickly; thesis results still use 10. |
| Checkpoint interval | 600 steps | Creates a mid-run checkpoint for the resume test. |
| Log interval | 200 steps | Makes progress visible during the short run. |

## 8. Current interpretation

The code structurally implements one policy for both swing-up and stabilization.
The reward and episode do not switch controllers or modes. Success is only
established when deterministic evaluation shows both entry into the upright
zone and sustained stability. Early full-run evaluations with zero swing-up are
learning results, not evidence that the architecture already satisfies the
performance objective.

## 9. Revised V3 curriculum experiment

The completed V2 baseline reached 500,000 steps but produced zero swing-ups in
ten final deterministic trials. `configs/sac_curriculum_v3.json` is a new named
experiment and does not overwrite that baseline.

Unchanged parameters include the frozen V2 plant and actuator map, four-state
observation, one-dimensional action, 100 Hz policy rate, two 256-unit hidden
layers, learning rates of 0.0003, `tau=0.005`, batch size 256, one update per
environment step, +/-155-degree theta limit, -150 limit penalty, and ten
downward-start evaluation trials.

| V3 parameter | Value | Why this value is used |
| --- | ---: | --- |
| Discount factor `gamma` | 0.998 | At 100 Hz, the approximate discounted horizon becomes five seconds instead of one second with 0.99. This better covers the delayed benefit of swing-up. |
| Theta reward weight | 0.020 | Allows more of the available arm travel for energy injection while the hard +/-155-degree safety termination remains active. |
| Theta-velocity weight | 0.001 | Reduces the transient cost of the arm speeds needed for swing-up; it remains positive to discourage needless motion. |
| Alpha-velocity weight | 0.0002 | Reduces the transient cost of a fast pendulum swing while retaining a settling incentive near upright. |
| Upright reward weight | 1.000 | Preserves upright position as the dominant objective. |
| Action weight | 0.001 | Preserved because its measured baseline contribution was already negligible. |
| Total steps | 600,000 | Supports three reset stages and leaves 240,000 final steps in the downward-dominated stage. |
| Replay capacity | 300,000 | Retains a broad mixture of curriculum transitions while limiting checkpoint size. |
| Random warm-up | 20,000 steps | Collects early upright, intermediate, and downward transitions before actor actions dominate. |
| Update start | 10,000 steps | Starts fitting from a diverse initial buffer while random collection continues through step 20,000. |

V3 training reset ranges are theta +/-10 degrees, theta velocity +/-5 degrees/s,
alpha velocity +/-5 degrees/s, downward alpha 170-190 degrees, uniform alpha
-180 to 180 degrees, and upright alpha +/-15 degrees.

| Training progress | Downward | Uniform alpha | Upright |
| --- | ---: | ---: | ---: |
| 0-25% | 20% | 40% | 40% |
| 25-60% | 40% | 40% | 20% |
| 60-100% | 70% | 20% | 10% |

The curriculum changes episode initial states only. It does not introduce a
second actor, controller handoff, or mode-dependent policy. Scheduled and final
evaluations always start within 170-190 degrees, so success remains a direct
test of downward-start swing-up and stabilization.

## 10. V4 safety correction

V3 was stopped at its 300,000-step checkpoint after the 275,000-step evaluation
reached the hard theta limit in all ten trials. With `gamma=0.998`, the magnitude
of 1,000 discounted unit penalties is approximately 432.47, so the original
-150 terminal penalty allowed early termination to produce a better target than
remaining downward.

| V4 parameter | Value | Why this value is used |
| --- | ---: | --- |
| Hard theta-limit penalty | 750 | Exceeds the approximately 432-unit full-episode discounted downward cost with margin for transient motion penalties. |
| Soft theta guard | +/-130 degrees | Leaves most of the validated arm envelope available while creating a 25-degree warning region before the +/-155-degree hard bound. |
| Guard penalty weight | 2.0 | Produces a smooth quadratic cost from zero at 130 degrees to 2 reward units at 155 degrees. |
| Guard sample activation rate | reported percentage | Measures how much evaluation time is spent in the warning region. |
| Guard episode activation rate | reported percentage | Measures how many trials enter the warning region at least once. |
| Maximum absolute theta | mean and maximum in degrees | Shows safety margin directly even when no limit termination occurs. |

All other V4 learning, curriculum, model, and evaluation parameters are identical
to V3. V4 begins from scratch because the V3 replay buffer and critics already
encode the early-termination shortcut.



