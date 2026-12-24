import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parent
V17_MODEL_PATH = ROOT / "models" / "furuta_v17_hardware_corrected_nominal.xml"
V17_ACTUATOR_MAP_PATH = (
    ROOT / "models" / "furuta_v17_hardware_corrected_actuator_map.json"
)


class FurutaEnv(gym.Env):
    def __init__(
        self,
        xml_path=None,
        actuator_map_path=None,
        max_episode_time=10.0,
        theta_limit=np.deg2rad(30.0),
        reward_weights=None,
        theta_limit_penalty=0.0,
        theta_guard=None,
        theta_guard_penalty_weight=0.0,
        theta_velocity_scale=np.deg2rad(400.0),
        alpha_velocity_scale=np.deg2rad(800.0),
        observation_theta_scale=None,
        initialization=None,
        domain_randomization=None,
        command_delay_steps=0,
        command_queue_observation_steps=0,
        capture_angle=np.deg2rad(45.0),
        stable_theta_limit=None,
        stable_theta_dot=None,
    ):
        # Anchor the default model to this module, independent of launch directory.
        # Explicit relative paths keep their normal working-directory meaning.
        model_path = (ROOT / "furuta.xml"
                      if xml_path is None else Path(xml_path).expanduser())
        # MuJoCo model and simulation data
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)

        # Pendulum energy constants derived from the validated XML.  V5 used
        # sqrt(g/l), which assumes a point mass and omits the pendulum's
        # centre-of-mass inertia.  The XML specifies both quantities, so use
        # the physical hinge inertia instead.
        pendulum_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "alpha"
        )
        if pendulum_joint_id < 0:
            raise ValueError("The model must contain an alpha joint")
        pendulum_body_id = int(self.model.jnt_bodyid[pendulum_joint_id])
        pendulum_axis = self.model.jnt_axis[pendulum_joint_id]
        pendulum_com = self.model.body_ipos[pendulum_body_id]
        perpendicular_com = pendulum_com - np.dot(
            pendulum_com, pendulum_axis
        ) * pendulum_axis
        self.pendulum_mass = float(self.model.body_mass[pendulum_body_id])
        self.pendulum_com_distance = float(np.linalg.norm(perpendicular_com))
        # The validated pendulum inertia frame is aligned with the body and
        # alpha rotates about body x, so body_inertia[..., 0] is I_com,x.
        self.pendulum_hinge_inertia = float(
            self.model.body_inertia[pendulum_body_id, 0]
            + self.pendulum_mass * self.pendulum_com_distance**2
        )
        gravity = float(np.linalg.norm(self.model.opt.gravity))
        self.pendulum_gravity_energy = (
            self.pendulum_mass * gravity * self.pendulum_com_distance
        )
        self.pendulum_natural_frequency = np.sqrt(
            self.pendulum_gravity_energy / self.pendulum_hinge_inertia
        )

        self.actuator_map = None
        self.positive_motor_id = None
        self.negative_motor_id = None

        if actuator_map_path is not None:
            map_path = Path(actuator_map_path).expanduser()
            self.actuator_map = json.loads(map_path.read_text(encoding="utf-8"))
            self.positive_deadzone_pwm = float(
                self.actuator_map["positive_deadzone_pwm"]
            )
            self.negative_deadzone_pwm = float(
                self.actuator_map["negative_deadzone_pwm"]
            )
            self.base_positive_deadzone_pwm = self.positive_deadzone_pwm
            self.base_negative_deadzone_pwm = self.negative_deadzone_pwm
            required_runtime = {
                "theta_frictionloss_dynamic",
                "theta_frictionloss_static",
                "theta_stribeck_velocity_rad_s",
                "actuator_time_constant_s",
            }
            missing_runtime = required_runtime - set(self.actuator_map)
            if missing_runtime:
                raise ValueError(
                    "Actuator map missing runtime parameters: "
                    f"{sorted(missing_runtime)}"
                )
            self.base_theta_friction_dynamic = float(
                self.actuator_map["theta_frictionloss_dynamic"]
            )
            self.base_theta_friction_static = float(
                self.actuator_map["theta_frictionloss_static"]
            )
            self.base_theta_stribeck_velocity = float(
                self.actuator_map["theta_stribeck_velocity_rad_s"]
            )
            self.base_actuator_time_constant = float(
                self.actuator_map["actuator_time_constant_s"]
            )
            if not (
                0.0 <= self.base_theta_friction_dynamic
                <= self.base_theta_friction_static
            ):
                raise ValueError(
                    "Theta friction must satisfy 0 <= dynamic <= static"
                )
            if self.base_theta_stribeck_velocity <= 0.0:
                raise ValueError("theta_stribeck_velocity_rad_s must be positive")
            if self.base_actuator_time_constant <= 0.0:
                raise ValueError("actuator_time_constant_s must be positive")
            for name, value in (
                ("positive_deadzone_pwm", self.positive_deadzone_pwm),
                ("negative_deadzone_pwm", self.negative_deadzone_pwm),
            ):
                if not 0.0 <= value < 255.0:
                    raise ValueError(f"{name} must be in [0, 255)")

            self.positive_motor_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                "arm_motor_positive",
            )
            self.negative_motor_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                "arm_motor_negative",
            )
            if self.positive_motor_id < 0 or self.negative_motor_id < 0:
                raise ValueError(
                    "The actuator map requires arm_motor_positive and "
                    "arm_motor_negative in the XML"
                )
        elif self.model.nu != 1:
            raise ValueError(
                "A multi-actuator model requires its companion actuator map"
            )

        # Timing
        self.frame_skip = 5
        self.physics_dt = self.model.opt.timestep
        self.control_dt = self.physics_dt * self.frame_skip

        self.max_episode_time = float(max_episode_time)
        self.theta_limit = float(theta_limit)
        self.theta_limit_penalty = float(theta_limit_penalty)
        self.theta_guard = (
            self.theta_limit if theta_guard is None else float(theta_guard)
        )
        self.theta_guard_penalty_weight = float(theta_guard_penalty_weight)
        self.theta_velocity_scale = float(theta_velocity_scale)
        self.alpha_velocity_scale = float(alpha_velocity_scale)
        self.observation_theta_scale = (
            self.theta_limit
            if observation_theta_scale is None
            else float(observation_theta_scale)
        )
        self.capture_angle = float(capture_angle)
        self.stable_theta_limit = (
            np.pi if stable_theta_limit is None else float(stable_theta_limit)
        )
        self.stable_theta_dot = (
            np.inf if stable_theta_dot is None else float(stable_theta_dot)
        )
        if self.max_episode_time <= 0.0:
            raise ValueError("max_episode_time must be positive")
        if not 0.0 < self.theta_limit <= np.pi:
            raise ValueError("theta_limit must be in (0, pi] radians")
        if self.theta_limit_penalty < 0.0:
            raise ValueError("theta_limit_penalty must be nonnegative")
        if not 0.0 < self.theta_guard <= self.theta_limit:
            raise ValueError("theta_guard must be in (0, theta_limit]")
        if self.theta_guard_penalty_weight < 0.0:
            raise ValueError("theta_guard_penalty_weight must be nonnegative")
        if self.theta_velocity_scale <= 0.0 or self.alpha_velocity_scale <= 0.0:
            raise ValueError("Observation velocity scales must be positive")
        if self.observation_theta_scale <= 0.0:
            raise ValueError("Observation theta scale must be positive")
        if not 0.0 < self.capture_angle <= np.pi:
            raise ValueError("capture_angle must be in (0, pi] radians")
        if not 0.0 < self.stable_theta_limit <= np.pi:
            raise ValueError("stable_theta_limit must be in (0, pi] radians")
        if self.stable_theta_dot <= 0.0:
            raise ValueError("stable_theta_dot must be positive")
        if (
            self.theta_guard_penalty_weight > 0.0
            and self.theta_guard >= self.theta_limit
        ):
            raise ValueError(
                "A positive theta guard penalty needs theta_guard < theta_limit"
            )

        default_reward_weights = {
            "angle": 1.0,
            "energy": 0.25,
            "upright_bonus": 1.0,
            "stable_bonus": 1.0,
            "theta": 0.1,
            "theta_dot": 0.01,
            "alpha_dot": 0.01,
            "action": 0.01,
            "capture_alpha_dot": 0.0,
            "capture_theta": 0.0,
            "capture_theta_dot": 0.0,
            "capture_action": 0.0,
            "action_delta": 0.0,
        }
        self.reward_weights = default_reward_weights.copy()
        if reward_weights is not None:
            unknown = set(reward_weights) - set(default_reward_weights)
            if unknown:
                raise ValueError(f"Unknown reward weights: {sorted(unknown)}")
            self.reward_weights.update(
                {name: float(value) for name, value in reward_weights.items()}
            )
        if any(value < 0.0 for value in self.reward_weights.values()):
            raise ValueError("Reward weights must be nonnegative")

        self.initialization = initialization or {
            "theta_deg": [-10.0, 10.0],
            "theta_dot_deg_s": [-5.0, 5.0],
            "alpha_dot_deg_s": [-5.0, 5.0],
            "alpha_ranges_deg": {"downward": [170.0, 190.0]},
            "curriculum": [
                {
                    "until_progress": 1.0,
                    "probabilities": {"downward": 1.0},
                }
            ],
        }
        self._validate_initialization()

        self.domain_randomization = domain_randomization
        self.command_delay_steps = int(command_delay_steps)
        if self.command_delay_steps < 0:
            raise ValueError("command_delay_steps must be nonnegative")
        self.command_queue_observation_steps = int(
            command_queue_observation_steps
        )
        if self.command_queue_observation_steps < 0:
            raise ValueError(
                "command_queue_observation_steps must be nonnegative"
            )
        if (
            self.command_queue_observation_steps > 0
            and self.command_delay_steps == 0
        ):
            raise ValueError(
                "Delay-aware observations require command_delay_steps > 0"
            )
        self._validate_domain_randomization()

        theta_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "theta"
        )
        self.theta_dof_id = int(self.model.jnt_dofadr[theta_joint_id])
        self.alpha_dof_id = int(self.model.jnt_dofadr[pendulum_joint_id])
        self.base_theta_damping = float(self.model.dof_damping[self.theta_dof_id])
        self.base_alpha_damping = float(self.model.dof_damping[self.alpha_dof_id])
        self.base_positive_gear = (
            float(self.model.actuator_gear[self.positive_motor_id, 0])
            if self.positive_motor_id is not None else None
        )
        self.base_negative_gear = (
            float(self.model.actuator_gear[self.negative_motor_id, 0])
            if self.negative_motor_id is not None else None
        )

        # Evaluation thresholds from the proposal
        self.upright_angle = np.deg2rad(10)
        self.stable_alpha_dot = np.deg2rad(20)

        # The policy sees a periodic alpha representation and normalized values:
        # [theta/observation_theta_scale, sin(alpha), cos(alpha),
        #  theta_dot/theta_velocity_scale, alpha_dot/alpha_velocity_scale,
        #  pending_command_1, pending_command_2, ...].
        # This removes the discontinuity where one physical pendulum orientation
        # appeared as alpha, alpha+2*pi, ... in V4.  Pending commands are opt-in
        # so existing five-state checkpoints remain exactly compatible.
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(5 + self.command_queue_observation_steps,),
            dtype=np.float32,
        )

        if self.actuator_map is None:
            # Legacy model: the policy action is the sole MuJoCo control.
            action_low = self.model.actuator_ctrlrange[0, 0]
            action_high = self.model.actuator_ctrlrange[0, 1]
        else:
            # Validated model: the policy action represents normalized hardware
            # PWM. The measured dead zone is applied before MuJoCo actuation.
            action_low = -1.0
            action_high = 1.0

        self.action_space = gym.spaces.Box(
            low=np.array([action_low], dtype=np.float32),
            high=np.array([action_high], dtype=np.float32),
            dtype=np.float32,
        )

    @classmethod
    def v17_hardware_corrected(cls, **kwargs):
        """Construct the high-amplitude hardware-corrected V17 plant."""
        return cls(
            xml_path=V17_MODEL_PATH,
            actuator_map_path=V17_ACTUATOR_MAP_PATH,
            **kwargs,
        )

    def _validate_domain_randomization(self):
        if self.domain_randomization is None:
            return
        required = {
            "positive_gear_multiplier",
            "negative_gear_multiplier",
            "theta_damping_multiplier",
            "alpha_damping_multiplier",
            "positive_deadzone_pwm",
            "negative_deadzone_pwm",
            "theta_frictionloss_dynamic",
            "theta_frictionloss_static",
            "theta_stribeck_velocity_rad_s",
            "actuator_time_constant_s",
            "command_delay_steps",
            "curriculum",
        }
        missing = required - set(self.domain_randomization)
        if missing:
            raise ValueError(
                f"Missing domain randomization settings: {sorted(missing)}"
            )
        for name in required - {"curriculum"}:
            values = self.domain_randomization[name]
            self._validate_range(f"domain_randomization.{name}", values)
            low, high = (float(value) for value in values)
            if low < 0.0:
                raise ValueError(f"domain_randomization.{name} must be nonnegative")
            if name == "command_delay_steps" and (
                not low.is_integer() or not high.is_integer()
            ):
                raise ValueError("command delay bounds must be integers")
        dynamic_high = float(
            self.domain_randomization["theta_frictionloss_dynamic"][1]
        )
        static_low = float(
            self.domain_randomization["theta_frictionloss_static"][0]
        )
        if dynamic_high > static_low:
            raise ValueError(
                "Randomized friction ranges must guarantee dynamic <= static"
            )
        curriculum = self.domain_randomization["curriculum"]
        if not isinstance(curriculum, list) or not curriculum:
            raise ValueError("domain randomization curriculum must be nonempty")
        previous_until = 0.0
        for stage in curriculum:
            until = float(stage["until_progress"])
            strength = float(stage["strength"])
            if not previous_until < until <= 1.0:
                raise ValueError(
                    "domain randomization curriculum boundaries must increase"
                )
            if not 0.0 <= strength <= 1.0:
                raise ValueError("domain randomization strength must be in [0, 1]")
            previous_until = until
        if not np.isclose(previous_until, 1.0):
            raise ValueError(
                "domain randomization curriculum must finish at progress 1.0"
            )

    def _randomization_strength(self, training_progress):
        if self.domain_randomization is None:
            return 0.0
        for stage in self.domain_randomization["curriculum"]:
            if training_progress <= float(stage["until_progress"]):
                return float(stage["strength"])
        raise RuntimeError("No domain randomization curriculum stage selected")

    def _configure_episode_dynamics(self, training_progress=0.0):
        strength = self._randomization_strength(float(training_progress))
        if self.domain_randomization is None:
            positive_multiplier = 1.0
            negative_multiplier = 1.0
            theta_damping_multiplier = 1.0
            alpha_damping_multiplier = 1.0
            positive_deadzone_pwm = self.base_positive_deadzone_pwm
            negative_deadzone_pwm = self.base_negative_deadzone_pwm
            theta_friction_dynamic = self.base_theta_friction_dynamic
            theta_friction_static = self.base_theta_friction_static
            theta_stribeck_velocity = self.base_theta_stribeck_velocity
            actuator_time_constant = self.base_actuator_time_constant
            delay_steps = self.command_delay_steps
        else:
            def sample(name, nominal):
                low, high = (
                    float(value) for value in self.domain_randomization[name]
                )
                effective_low = nominal + strength * (low - nominal)
                effective_high = nominal + strength * (high - nominal)
                return float(self.np_random.uniform(effective_low, effective_high))

            positive_multiplier = sample("positive_gear_multiplier", 1.0)
            negative_multiplier = sample("negative_gear_multiplier", 1.0)
            theta_damping_multiplier = sample("theta_damping_multiplier", 1.0)
            alpha_damping_multiplier = sample("alpha_damping_multiplier", 1.0)
            positive_deadzone_pwm = sample(
                "positive_deadzone_pwm", self.base_positive_deadzone_pwm
            )
            negative_deadzone_pwm = sample(
                "negative_deadzone_pwm", self.base_negative_deadzone_pwm
            )
            theta_friction_dynamic = sample(
                "theta_frictionloss_dynamic",
                self.base_theta_friction_dynamic,
            )
            theta_friction_static = sample(
                "theta_frictionloss_static",
                self.base_theta_friction_static,
            )
            theta_stribeck_velocity = sample(
                "theta_stribeck_velocity_rad_s",
                self.base_theta_stribeck_velocity,
            )
            actuator_time_constant = sample(
                "actuator_time_constant_s",
                self.base_actuator_time_constant,
            )
            full_delay_low, full_delay_high = (
                int(value)
                for value in self.domain_randomization["command_delay_steps"]
            )
            delay_low = int(
                round(
                    self.command_delay_steps
                    + strength * (full_delay_low - self.command_delay_steps)
                )
            )
            delay_high = int(
                round(
                    self.command_delay_steps
                    + strength * (full_delay_high - self.command_delay_steps)
                )
            )
            delay_steps = int(
                self.np_random.integers(
                    min(delay_low, delay_high), max(delay_low, delay_high) + 1
                )
            )

        if self.positive_motor_id is not None:
            self.model.actuator_gear[self.positive_motor_id, 0] = (
                self.base_positive_gear * positive_multiplier
            )
            self.model.actuator_gear[self.negative_motor_id, 0] = (
                self.base_negative_gear * negative_multiplier
            )
        self.model.dof_damping[self.theta_dof_id] = (
            self.base_theta_damping * theta_damping_multiplier
        )
        self.model.dof_damping[self.alpha_dof_id] = (
            self.base_alpha_damping * alpha_damping_multiplier
        )
        self.positive_deadzone_pwm = positive_deadzone_pwm
        self.negative_deadzone_pwm = negative_deadzone_pwm
        self.theta_friction_dynamic = theta_friction_dynamic
        self.theta_friction_static = theta_friction_static
        self.theta_stribeck_velocity = theta_stribeck_velocity
        self.actuator_time_constant = actuator_time_constant
        self.motor_state = 0.0
        self.target_motor_control = 0.0
        self.episode_dynamics = {
            "randomization_strength": strength,
            "positive_gear_multiplier": positive_multiplier,
            "negative_gear_multiplier": negative_multiplier,
            "theta_damping_multiplier": theta_damping_multiplier,
            "alpha_damping_multiplier": alpha_damping_multiplier,
            "positive_deadzone_pwm": positive_deadzone_pwm,
            "negative_deadzone_pwm": negative_deadzone_pwm,
            "theta_frictionloss_dynamic": theta_friction_dynamic,
            "theta_frictionloss_static": theta_friction_static,
            "theta_stribeck_velocity_rad_s": theta_stribeck_velocity,
            "actuator_time_constant_s": actuator_time_constant,
            "command_delay_steps": delay_steps,
        }
        self.action_delay_queue = [0.0] * delay_steps

    def map_normalized_pwm(self, action_value):
        """Map normalized PWM to the two directional MuJoCo controls."""
        if self.actuator_map is None:
            raise RuntimeError("No actuator map is configured for this environment")

        pwm = float(action_value) * 255.0
        positive_control = 0.0
        negative_control = 0.0

        if pwm > self.positive_deadzone_pwm:
            positive_control = (
                (pwm - self.positive_deadzone_pwm)
                / (255.0 - self.positive_deadzone_pwm)
            )
        elif pwm < -self.negative_deadzone_pwm:
            negative_control = (
                (pwm + self.negative_deadzone_pwm)
                / (255.0 - self.negative_deadzone_pwm)
            )

        return positive_control, negative_control

    def apply_action(self, action_value):
        if self.actuator_map is None:
            self.data.ctrl[0] = action_value
            return {
                "effective_positive_control": max(action_value, 0.0),
                "effective_negative_control": min(action_value, 0.0),
            }

        positive_control, negative_control = self.map_normalized_pwm(action_value)
        self.target_motor_control = positive_control + negative_control
        return {
            "effective_positive_control": positive_control,
            "effective_negative_control": negative_control,
        }

    def _apply_actuator_substep(self):
        if self.actuator_map is None:
            return
        response = 1.0 - np.exp(-self.physics_dt / self.actuator_time_constant)
        self.motor_state += response * (
            self.target_motor_control - self.motor_state
        )
        speed = abs(float(self.data.qvel[self.theta_dof_id]))
        blend = np.exp(-((speed / self.theta_stribeck_velocity) ** 2))
        self.model.dof_frictionloss[self.theta_dof_id] = (
            self.theta_friction_dynamic
            + (self.theta_friction_static - self.theta_friction_dynamic)
            * blend
        )
        self.data.ctrl[:] = 0.0
        self.data.ctrl[self.positive_motor_id] = max(self.motor_state, 0.0)
        self.data.ctrl[self.negative_motor_id] = min(self.motor_state, 0.0)

    def get_physical_state(self):
        theta = self.data.qpos[0]

        # Thesis convention: alpha = 0 means upright.
        alpha = self.angle_to_upright(self.data.qpos[1] - np.pi)

        theta_dot = self.data.qvel[0]
        alpha_dot = self.data.qvel[1]

        return np.array(
            [theta, alpha, theta_dot, alpha_dot],
            dtype=np.float32,
        )

    def get_state(self):
        theta, alpha, theta_dot, alpha_dot = self.get_physical_state()
        state = [
            theta / self.observation_theta_scale,
            np.sin(alpha),
            np.cos(alpha),
            theta_dot / self.theta_velocity_scale,
            alpha_dot / self.alpha_velocity_scale,
        ]
        if self.command_queue_observation_steps:
            pending = list(self.action_delay_queue)
            pending.extend(
                [0.0]
                * max(0, self.command_queue_observation_steps - len(pending))
            )
            state.extend(pending[: self.command_queue_observation_steps])
        return np.asarray(state, dtype=np.float32)

    @staticmethod
    def _validate_range(name, values):
        if not isinstance(values, list) or len(values) != 2:
            raise ValueError(f"{name} must be a two-value list")
        low, high = (float(value) for value in values)
        if not np.isfinite([low, high]).all() or low > high:
            raise ValueError(f"{name} must contain finite low <= high values")

    def _validate_initialization(self):
        required = {"theta_deg", "theta_dot_deg_s", "alpha_dot_deg_s",
                    "alpha_ranges_deg", "curriculum"}
        missing = required - set(self.initialization)
        if missing:
            raise ValueError(f"Missing initialization settings: {sorted(missing)}")
        for name in ("theta_deg", "theta_dot_deg_s", "alpha_dot_deg_s"):
            self._validate_range(f"initialization.{name}", self.initialization[name])

        alpha_ranges = self.initialization["alpha_ranges_deg"]
        if "downward" not in alpha_ranges:
            raise ValueError("initialization.alpha_ranges_deg needs 'downward'")
        for mode, values in alpha_ranges.items():
            self._validate_range(
                f"initialization.alpha_ranges_deg.{mode}", values
            )

        curriculum = self.initialization["curriculum"]
        if not isinstance(curriculum, list) or not curriculum:
            raise ValueError("initialization.curriculum must be a nonempty list")
        previous_until = 0.0
        for index, stage in enumerate(curriculum):
            until = float(stage["until_progress"])
            if not previous_until < until <= 1.0:
                raise ValueError(
                    "initialization curriculum boundaries must increase in (0, 1]"
                )
            previous_until = until
            probabilities = stage["probabilities"]
            if not probabilities:
                raise ValueError(f"Curriculum stage {index} has no probabilities")
            unknown = set(probabilities) - set(alpha_ranges)
            if unknown:
                raise ValueError(
                    f"Curriculum stage {index} has unknown modes: {sorted(unknown)}"
                )
            values = np.asarray(list(probabilities.values()), dtype=float)
            if np.any(values < 0.0) or not np.isclose(values.sum(), 1.0):
                raise ValueError(
                    f"Curriculum stage {index} probabilities must be nonnegative "
                    "and sum to 1"
                )
        if not np.isclose(previous_until, 1.0):
            raise ValueError("The final curriculum stage must end at progress 1.0")

    def _choose_initialization_mode(self, options):
        forced_mode = options.get("initialization_mode")
        alpha_ranges = self.initialization["alpha_ranges_deg"]
        if forced_mode is not None:
            if forced_mode not in alpha_ranges:
                raise ValueError(f"Unknown initialization_mode: {forced_mode}")
            return forced_mode

        progress = float(options.get("training_progress", 0.0))
        if not 0.0 <= progress <= 1.0:
            raise ValueError("training_progress must be in [0, 1]")
        for stage in self.initialization["curriculum"]:
            if progress <= float(stage["until_progress"]):
                probabilities = stage["probabilities"]
                modes = list(probabilities)
                return str(
                    self.np_random.choice(
                        modes,
                        p=[float(probabilities[mode]) for mode in modes],
                    )
                )
        raise RuntimeError("No initialization curriculum stage selected")

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}

        # Reset MuJoCo state
        mujoco.mj_resetData(self.model, self.data)
        self._configure_episode_dynamics(
            float(options.get("training_progress", 0.0))
        )

        # Episode tracking
        self.has_swung_up = False
        self.swing_up_time = None
        self.stable_start_time = None
        self.stabilization_time = None
        self.balance_time = 0.0
        self.theta_guard_steps = 0
        self.theta_guard_reached = False
        self.max_abs_theta = 0.0
        self.min_abs_alpha_error = np.pi
        self.action_magnitude_sum = 0.0
        self.episode_steps = 0
        self.episode_reward = 0.0
        self.episode_metrics = None
        self.previous_requested_action = 0.0

        # The training curriculum broadens state coverage while evaluation can
        # force the physical downward start through initialization_mode.
        initialization_mode = self._choose_initialization_mode(options)
        theta = self.np_random.uniform(
            *np.deg2rad(self.initialization["theta_deg"]),
        )

        alpha_thesis = self.np_random.uniform(
            *np.deg2rad(
                self.initialization["alpha_ranges_deg"][initialization_mode]
            ),
        )

        theta_dot = self.np_random.uniform(
            *np.deg2rad(self.initialization["theta_dot_deg_s"]),
        )

        alpha_dot = self.np_random.uniform(
            *np.deg2rad(self.initialization["alpha_dot_deg_s"]),
        )

        # Convert thesis alpha back to the MuJoCo raw joint coordinate
        raw_alpha = alpha_thesis + np.pi

        self.data.qpos[0] = theta
        self.data.qpos[1] = raw_alpha
        self.data.qvel[0] = theta_dot
        self.data.qvel[1] = alpha_dot

        mujoco.mj_forward(self.model, self.data)

        observation = self.get_state()
        physical_state = self.get_physical_state()
        info = {
            "initialization_mode": initialization_mode,
            "training_progress": float(options.get("training_progress", 0.0)),
            "physical_state": physical_state.copy(),
            "episode_dynamics": self.episode_dynamics.copy(),
        }

        return observation, info

    def step(self, action):
        # Clip the requested action to the MuJoCo actuator limits
        action_value = float(
            np.clip(
                action[0],
                self.action_space.low[0],
                self.action_space.high[0],
            )
        )

        # Apply the command after the sampled controller/transport delay.
        self.action_delay_queue.append(action_value)
        applied_action = self.action_delay_queue.pop(0)
        control_info = self.apply_action(applied_action)
        for _ in range(self.frame_skip):
            self._apply_actuator_substep()
            mujoco.mj_step(self.model, self.data)

        observation = self.get_state()
        physical_state = self.get_physical_state()

        theta, alpha, theta_dot, alpha_dot = physical_state
        alpha_error = self.angle_to_upright(alpha)
        abs_theta = abs(float(theta))
        self.max_abs_theta = max(self.max_abs_theta, abs_theta)
        self.min_abs_alpha_error = min(
            self.min_abs_alpha_error, abs(float(alpha_error))
        )
        self.action_magnitude_sum += abs(action_value)
        self.episode_steps += 1

        theta_guard_activated = bool(
            self.theta_guard < self.theta_limit and abs_theta >= self.theta_guard
        )
        if theta_guard_activated:
            self.theta_guard_steps += 1
            self.theta_guard_reached = True

        is_upright = abs(alpha_error) <= self.upright_angle
        is_centered = abs_theta <= self.stable_theta_limit
        is_arm_quiet = abs(theta_dot) <= self.stable_theta_dot
        is_stable = (
            abs(alpha_error) <= self.upright_angle
            and abs(alpha_dot) <= self.stable_alpha_dot
            and is_centered
            and is_arm_quiet
        )

        # Track current uninterrupted stable period and accumulated balance time
        if is_stable:
            if self.stable_start_time is None:
                self.stable_start_time = self.data.time
            self.balance_time += self.control_dt
        else:
            self.stable_start_time = None

        # Record the first entry into the upright zone
        if is_upright and not self.has_swung_up:
            self.has_swung_up = True
            self.swing_up_time = self.data.time

        # Reward and cumulative episode return
        reward, reward_components = self.compute_reward(
            physical_state, action_value, is_upright, is_stable
        )
        self.previous_requested_action = action_value

        theta_limit_reached = bool(abs(theta) >= self.theta_limit)
        if theta_limit_reached:
            reward -= self.theta_limit_penalty
        self.episode_reward += reward

        # The proposal terminates simulated episodes at the arm travel bound.
        terminated = theta_limit_reached
        truncated = bool(self.data.time >= self.max_episode_time)
        episode_done = terminated or truncated

        # Finalize trial-level metrics only when the episode ends
        if episode_done:
            if is_stable:
                self.stabilization_time = self.stable_start_time
            else:
                self.stabilization_time = None

            swing_up_success = self.has_swung_up

            self.episode_metrics = {
                "swing_up_success": swing_up_success,
                "swing_up_time": self.swing_up_time,
                "stabilization_time": self.stabilization_time,
                "balance_time": self.balance_time,
                "theta_guard_steps": self.theta_guard_steps,
                "theta_guard_reached": self.theta_guard_reached,
                "max_abs_theta": self.max_abs_theta,
                "min_abs_alpha_error": self.min_abs_alpha_error,
                "mean_abs_requested_action": (
                    self.action_magnitude_sum / self.episode_steps
                ),
                "cumulative_reward": self.episode_reward,
            }
        else:
            swing_up_success = None

        info = {
            "time": self.data.time,
            "physical_state": physical_state.copy(),
            "requested_action": action_value,
            "applied_action": applied_action,
            "requested_pwm": (
                action_value * 255.0 if self.actuator_map is not None else None
            ),
            "applied_pwm": (
                applied_action * 255.0 if self.actuator_map is not None else None
            ),
            "command_delay_steps": self.episode_dynamics["command_delay_steps"],
            **control_info,
            "theta_limit_reached": theta_limit_reached,
            "safety_envelope_activated": theta_limit_reached,
            "theta_guard_activated": theta_guard_activated,
            "theta_guard_penalty": self.compute_theta_guard_penalty(
                theta
            ),
            "reward_components": reward_components,
            "is_upright": bool(is_upright),
            "is_centered": bool(is_centered),
            "is_arm_quiet": bool(is_arm_quiet),
            "is_stable": bool(is_stable),
            "alpha_error": float(alpha_error),
            "has_swung_up": self.has_swung_up,
            "swing_up_time": self.swing_up_time,
            "stable_start_time": self.stable_start_time,
            "stabilization_time": self.stabilization_time,
            "balance_time": self.balance_time,
            "swing_up_success": swing_up_success,
            "episode_reward": self.episode_reward,
            "episode_metrics": self.episode_metrics,
        }

        return observation, reward, terminated, truncated, info

    def compute_reward(self, state, action_value, is_upright, is_stable):
        theta = state[0]
        alpha = state[1]
        theta_dot = state[2]
        alpha_dot = state[3]

        alpha_error = self.angle_to_upright(alpha)
        # V4 used cos(alpha), whose slope is zero at the exact downward start.
        # Angular distance supplies a stronger dense signal throughout swing-up.
        angle_score = 1.0 - abs(float(alpha_error)) / np.pi

        # Approximate normalized pendulum energy.  The upright target is +1.
        # Unlike V5, the kinetic term includes the XML's COM inertia.
        normalized_energy = (
            np.cos(alpha)
            + 0.5
            * self.pendulum_hinge_inertia
            * alpha_dot**2
            / self.pendulum_gravity_energy
        )
        energy_score = np.exp(-abs(float(normalized_energy) - 1.0))
        capture_proximity = max(
            0.0, 1.0 - abs(float(alpha_error)) / self.capture_angle
        ) ** 2
        action_delta = action_value - self.previous_requested_action

        components = {
            "angle": self.reward_weights["angle"] * angle_score,
            "energy": self.reward_weights["energy"] * energy_score,
            "upright_bonus": (
                self.reward_weights["upright_bonus"] if is_upright else 0.0
            ),
            "stable_bonus": (
                self.reward_weights["stable_bonus"] if is_stable else 0.0
            ),
            "theta": -self.reward_weights["theta"] * theta**2,
            "theta_dot": -self.reward_weights["theta_dot"] * theta_dot**2,
            "alpha_dot": -self.reward_weights["alpha_dot"] * alpha_dot**2,
            "action": -self.reward_weights["action"] * action_value**2,
            "capture_alpha_dot": -self.reward_weights["capture_alpha_dot"]
            * capture_proximity
            * alpha_dot**2,
            "capture_theta": -self.reward_weights["capture_theta"]
            * capture_proximity
            * theta**2,
            "capture_theta_dot": -self.reward_weights["capture_theta_dot"]
            * capture_proximity
            * theta_dot**2,
            "capture_action": -self.reward_weights["capture_action"]
            * capture_proximity
            * action_value**2,
            "action_delta": -self.reward_weights["action_delta"]
            * action_delta**2,
            "theta_guard": -self.compute_theta_guard_penalty(theta),
        }
        reward = float(sum(components.values()))
        return reward, {name: float(value) for name, value in components.items()}

    def compute_theta_guard_penalty(self, theta):
        if (
            self.theta_guard_penalty_weight <= 0.0
            or self.theta_guard >= self.theta_limit
        ):
            return 0.0
        excess = max(abs(float(theta)) - self.theta_guard, 0.0)
        normalized_excess = excess / (self.theta_limit - self.theta_guard)
        return self.theta_guard_penalty_weight * normalized_excess**2

    def angle_to_upright(self, alpha):
        return np.arctan2(
            np.sin(alpha),
            np.cos(alpha),
        )
