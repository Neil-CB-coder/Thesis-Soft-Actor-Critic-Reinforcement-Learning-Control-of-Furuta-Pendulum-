# Furuta Pendulum V8 SAC Package

This folder is a self-contained record of the V8 simulation training phase. V8
uses one Soft Actor-Critic (SAC) policy for downward swing-up, capture, and
upright stabilization. The selected policy is checkpoint `step_000260000.pt`.

## Important result and current status

The selected checkpoint passed the recorded deterministic evaluations:

- downward swing-up success: 100%;
- mean downward swing-up time: 2.417 s;
- mean downward stabilization time: 2.512 s;
- mean downward balance time: 7.498 s of each 10 s episode;
- maximum observed absolute theta: 87.668 degrees;
- theta guard episode rate: 0%;
- hard theta-limit activation rate: 0%;
- upright-start success: 100%;
- middle-start success: 100%.

These results establish V8 as a successful nominal simulation policy. Expanded
robustness testing and hardware validation are still required.

## Main files

- `view_v8_policy.py`: live V8 swing-up and stabilization viewer.
- `RUN_V8_MUJOCO_VIEWER.bat`: Windows viewer launcher.
- `train_sac.py`: SAC training loop.
- `evaluate_sac.py`: deterministic checkpoint evaluation.
- `furuta_env.py`: Gymnasium/MuJoCo environment, reward, safety logic, and PWM mapping.
- `sac_agent.py`, `networks.py`, `replay_buffer.py`: SAC implementation.
- `prepare_cem_demonstrations.py`: constructs safe replay demonstrations from the CEM sequence.
- `configs/sac_v8_cem_seeded.json`: full V8 training configuration.
- `configs/sac_v8_cem_seeded_smoke.json`: short smoke-test configuration.
- `training_runs/v8_cem_seeded_20260913`: complete V8 run, checkpoints, logs, plots, and evaluations.
- `training_runs/v8_cem_seeded_20260913/BEST_CHECKPOINT.json`: checkpoint-selection record.
- `models/furuta_hardware_supported_v3.xml`: MuJoCo physics model used for V8 training.
- `models/furuta_hardware_supported_v3_actuator_map.json`: measured directional PWM dead zones.
- `models/furuta_v8_viewer.xml`: display-only STL assembly used by the viewer.
- `demonstrations/cem_successful_rollouts_v1.npz`: 20 successful CEM rollouts and 16,000 replay transitions.

## Selected checkpoint

Path:

```text
training_runs/v8_cem_seeded_20260913/checkpoints/step_000260000.pt
```

The selected checkpoint was preferred over the final 270,000-step checkpoint
because it provided the best recorded safety/performance tradeoff among the
late checkpoints with 100% success.

## SAC parameters

### Policy and critic networks

| Parameter | V8 value |
|---|---:|
| Observation dimension | 5 |
| Action dimension | 1 |
| Action range | -1 to +1 |
| Hidden layers | 2 per network |
| Units per hidden layer | 256 |
| Hidden activation | ReLU |
| Actor distribution | Squashed Gaussian |
| Actor log-standard-deviation bounds | -20 to +2 |
| Deterministic evaluation action | tanh of actor mean |
| Critics | Two independent Q networks |
| Target critics | One target for each critic |
| Target entropy | -1 |
| Initial entropy temperature | 1.0 (`log_alpha = 0`) |
| Entropy tuning | Automatic |
| Optimizer | Adam |

The observation is:

```text
[theta/theta_limit,
 sin(alpha),
 cos(alpha),
 theta_dot/theta_velocity_scale,
 alpha_dot/alpha_velocity_scale]
```

The periodic sine/cosine representation avoids an angle discontinuity at
plus/minus 180 degrees.

### Optimization and replay

| Parameter | V8 value |
|---|---:|
| Actor learning rate | 0.0003 |
| Critic learning rate | 0.0003 |
| Entropy-temperature learning rate | 0.0003 |
| Discount factor gamma | 0.998 |
| Soft target-update coefficient tau | 0.005 |
| Critic loss | Mean squared error |
| Replay capacity | 120,000 transitions |
| Batch size | 256 |
| Random-action warmup | 10,000 steps |
| First permitted update | Step 5,000, subject to replay size |
| Gradient updates per environment step | 1 |
| Total training steps | 270,000 |
| Training seed | 202609132 |
| Evaluation interval | 10,000 steps |
| Evaluation episodes per mode | 10 |
| Checkpoint interval | 10,000 steps |
| Logging interval | 1,000 steps |

Only a theta-limit termination is stored as a terminal transition. A 10-second
time-limit truncation does not set the replay-buffer terminal flag.

### CEM replay seeding

| Parameter | Value |
|---|---:|
| Accepted demonstration rollouts | 20 |
| Replay transitions | 16,000 |
| CEM action segments | 32 |
| Requested segment duration | 0.25 s |
| Control steps per segment | 25 |
| Demonstration-generation seed | 202609133 |
| Maximum generation attempts | 400 |
| Action perturbation standard deviation | 0.005 normalized action |

An accepted demonstration had to reach upright, complete the full sequence,
and avoid theta-limit termination. CEM supplied replay examples; the deployed
controller remains the trained SAC actor.

## Training initialization curriculum

| State quantity or mode | V8 value |
|---|---:|
| Initial theta | Uniform from -10 to +10 degrees |
| Initial theta velocity | Uniform from -5 to +5 degrees/s |
| Initial alpha velocity | Uniform from -5 to +5 degrees/s |
| Downward alpha range | 170 to 190 degrees |
| Uniform alpha range | -180 to +180 degrees |
| Middle alpha range | -120 to +120 degrees |
| Upright alpha range | -15 to +15 degrees |
| Downward reset probability | 0.70 |
| Uniform reset probability | 0.15 |
| Middle reset probability | 0.10 |
| Upright reset probability | 0.05 |

The curriculum selects reset states; it does not switch between controllers.

## Reward parameters

The per-step reward is the sum of the following weighted terms:

| Reward component | V8 weight |
|---|---:|
| Angular-distance score | 1.0 |
| Pendulum-energy score | 0.35 |
| Upright bonus | 1.5 |
| Stable bonus | 2.0 |
| Theta squared penalty | 0.015 |
| Theta-velocity squared penalty | 0.0005 |
| Alpha-velocity squared penalty | 0.0001 |
| Action squared penalty | 0.0005 |
| Theta-guard quadratic penalty weight | 3.0 |
| Hard theta-limit event penalty | 750.0 |

Upright means absolute alpha error no greater than 10 degrees. Stable means
the same angle condition plus absolute alpha velocity no greater than 20
degrees/s.

## MuJoCo physics parameters used for V8 training

Physics model: `models/furuta_hardware_supported_v3.xml`.

### Simulation timing and limits

| Parameter | V8 value |
|---|---:|
| MuJoCo physics timestep | 0.002 s (500 Hz) |
| Physics steps per action | 5 |
| Policy/control interval | 0.010 s (100 Hz) |
| Episode duration | 10.0 s |
| Gravity | (0, 0, -9.81) m/s^2 |
| Hard theta limit | +/-155 degrees |
| Soft theta guard | +/-130 degrees |
| Theta observation velocity scale | 400 degrees/s |
| Alpha observation velocity scale | 800 degrees/s |
| STL scale | 0.001 on each axis |
| Mesh contacts | Disabled (`contype=0`, `conaffinity=0`) |

### Theta arm body and joint

| Parameter | V8 value |
|---|---:|
| Joint type | Hinge |
| Joint axis | (0, 0, 1) |
| Damping | 0.03768622945940115 |
| Stiffness | 0.013106442004180584 |
| Friction loss | 0.0016823806751752512 |
| Arm mass | 0.280400 kg |
| Arm center of mass | (0.090000, 0, 0) m |
| Arm diagonal inertia | (0.000001000, 0.002245537, 0.002245537) kg m^2 |

### Pendulum body and alpha joint

| Parameter | V8 value |
|---|---:|
| Joint location in training XML | (0.245000, 0.0000969, 0.4060917) m |
| Joint type | Hinge |
| Joint axis | (1, 0, 0) |
| Joint damping | 0.001543 |
| Pendulum mass | 0.020000 kg |
| Pendulum center of mass | (0, 0, -0.147000) m from hinge |
| Pendulum diagonal inertia | (0.000144060, 0.000144060, 0.000000100) kg m^2 |

The thesis alpha convention is 0 degrees upright and 180 degrees downward.
The environment converts that convention to the raw MuJoCo joint coordinate.

### Actuator and PWM mapping

| Parameter | V8 value |
|---|---:|
| Policy action | -1 to +1 |
| Requested PWM | action multiplied by 255 |
| Positive PWM dead zone | 48.8 |
| Negative PWM dead zone | 58.66 |
| Positive motor gear | 0.3369388946727032 |
| Negative motor gear | 0.3795276574109474 |
| Positive actuator control range | 0 to +1 |
| Negative actuator control range | -1 to 0 |

Above the appropriate measured dead zone, PWM is linearly remapped to its
directional MuJoCo actuator range.

## Viewer geometry and CAD discrepancy

The viewer uses the supplied `Furuta_Base.stl`, plus translation-only copies of
the supplied arm and pendulum meshes:

- `meshes/Furuta_RotArm_ViewerAligned.stl`;
- `meshes/Furuta_Pendulum_ViewerAligned.stl`.

The aligned copies change only the vertex origin so the STL theta hub sits on
the base shaft and the pendulum begins at its CAD hinge. Their shapes are not
remodeled. All components use MuJoCo's neutral gray material.

Mesh inspection places the CAD theta-hub to alpha-hinge distance near 173 mm,
whereas the V8 training physics XML places the alpha joint 245 mm from theta.
The viewer follows the CAD assembly for display, while SAC evaluation still
uses the unchanged 245 mm training dynamics. Measure the real hardware from
the center of the theta shaft to the center of the alpha hinge before hardware
training. If the hardware is not 245 mm, update the physics XML and reevaluate
or retrain the policy.

## Running the viewer

On this computer, double-click:

```text
RUN_V8_MUJOCO_VIEWER.bat
```

Or run from PowerShell in this folder:

```powershell
& 'C:\Users\Neil Christian\Desktop\Thesis\FurutaSimulation\.venv\Scripts\python.exe' view_v8_policy.py --repeat
```

The viewer loads step 260,000, starts from theta 0 degrees and alpha 180
degrees with zero velocity, holds the aligned starting pose for 1.5 seconds,
and repeats until its window is closed.

## Re-evaluating the selected checkpoint

Example 100-episode downward evaluation:

```powershell
& 'C:\Users\Neil Christian\Desktop\Thesis\FurutaSimulation\.venv\Scripts\python.exe' evaluate_sac.py training_runs\v8_cem_seeded_20260913\checkpoints\step_000260000.pt --episodes 100 --mode downward --output training_runs\v8_cem_seeded_20260913\manual_evaluations
```

## Python dependencies

The direct dependency list is in `requirements.txt`; exact resolved versions
are in `requirements-lock.txt`. The existing Python environment used on this
computer is:

```text
C:\Users\Neil Christian\Desktop\Thesis\FurutaSimulation\.venv
```

## Hardware deployment

The guarded first-stage hardware implementation is in `HARDWARE_DEPLOYMENT`.
Start with its `README_HARDWARE.md` and run the numbered files in order. The
commissioning firmware is limited to +/-60 PWM and +/-25 degrees theta, has a
60 ms command watchdog, and does not yet permit the full V8 swing-up envelope.

## Viewer troubleshooting: WinError 4551

Windows Smart App Control may block the unsigned native `mujoco.dll` or a
PyTorch DLL. This is a Windows Code Integrity decision, not a missing Python
package. VS Code is configured by `.vscode/settings.json` to use the project's
Python 3.12 environment; use `RUN_V8_MUJOCO_VIEWER.bat` rather than the generic
Python Run button if an old terminal still shows Python 3.14.

Microsoft currently provides no per-file exception for Smart App Control. The
native viewer can run only after Smart App Control is turned off in Windows
Security, or from a separate environment such as WSL. Changing that Windows
security setting requires an explicit user decision.
