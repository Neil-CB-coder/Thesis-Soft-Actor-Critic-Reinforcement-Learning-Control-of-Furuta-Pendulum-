import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parent
VALIDATED_MODEL_PATH = ROOT / "models" / "furuta_validated_v2.xml"
VALIDATED_ACTUATOR_MAP_PATH = ROOT / "models" / "furuta_validated_v2_actuator_map.json"


class FurutaEnv(gym.Env):
    def __init__(
        self,
        xml_path=None,
        actuator_map_path=None,
        max_episode_time=10.0,
        theta_limit=np.deg2rad(30.0),
        reward_weights=None,
        theta_limit_penalty=0.0,
    ):
        # Anchor the default model to this module, independent of launch directory.
        # Explicit relative paths keep their normal working-directory meaning.
        model_path = (ROOT / "furuta.xml"
                      if xml_path is None else Path(xml_path).expanduser())
        # MuJoCo model and simulation data
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)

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
        if self.max_episode_time <= 0.0:
            raise ValueError("max_episode_time must be positive")
        if not 0.0 < self.theta_limit <= np.pi:
            raise ValueError("theta_limit must be in (0, pi] radians")
        if self.theta_limit_penalty < 0.0:
            raise ValueError("theta_limit_penalty must be nonnegative")

        default_reward_weights = {
            "upright": 1.0,
            "theta": 0.1,
            "theta_dot": 0.01,
            "alpha_dot": 0.01,
            "action": 0.01,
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

        # Evaluation thresholds from the proposal
        self.upright_angle = np.deg2rad(10)
        self.stable_alpha_dot = np.deg2rad(20)

        # State: [theta, alpha, theta_dot, alpha_dot]
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(4,),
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
    def validated(cls, **kwargs):
        """Construct the frozen V2 coupled model with its actuator mapping."""
        return cls(
            xml_path=VALIDATED_MODEL_PATH,
            actuator_map_path=VALIDATED_ACTUATOR_MAP_PATH,
            **kwargs,
        )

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
        self.data.ctrl[:] = 0.0
        self.data.ctrl[self.positive_motor_id] = positive_control
        self.data.ctrl[self.negative_motor_id] = negative_control
        return {
            "effective_positive_control": positive_control,
            "effective_negative_control": negative_control,
        }

    def get_state(self):
        theta = self.data.qpos[0]

        # Thesis convention: alpha = 0 means upright.
        # Keep alpha continuous instead of wrapping at +/- pi.
        alpha = self.data.qpos[1] - np.pi

        theta_dot = self.data.qvel[0]
        alpha_dot = self.data.qvel[1]

        return np.array(
            [theta, alpha, theta_dot, alpha_dot],
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Reset MuJoCo state
        mujoco.mj_resetData(self.model, self.data)

        # Episode tracking
        self.has_swung_up = False
        self.swing_up_time = None
        self.stable_start_time = None
        self.stabilization_time = None
        self.balance_time = 0.0
        self.episode_reward = 0.0
        self.episode_metrics = None

        # Temporary randomized initial conditions
        theta = self.np_random.uniform(
            low=np.deg2rad(-10),
            high=np.deg2rad(10),
        )

        alpha_thesis = self.np_random.uniform(
            low=np.deg2rad(170),
            high=np.deg2rad(190),
        )

        theta_dot = self.np_random.uniform(
            low=np.deg2rad(-5),
            high=np.deg2rad(5),
        )

        alpha_dot = self.np_random.uniform(
            low=np.deg2rad(-5),
            high=np.deg2rad(5),
        )

        # Convert thesis alpha back to the MuJoCo raw joint coordinate
        raw_alpha = alpha_thesis + np.pi

        self.data.qpos[0] = theta
        self.data.qpos[1] = raw_alpha
        self.data.qvel[0] = theta_dot
        self.data.qvel[1] = alpha_dot

        mujoco.mj_forward(self.model, self.data)

        observation = self.get_state()
        info = {}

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

        # Apply one control action for one controller interval.
        control_info = self.apply_action(action_value)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        observation = self.get_state()

        alpha = observation[1]
        alpha_dot = observation[3]
        alpha_error = self.angle_to_upright(alpha)

        is_upright = abs(alpha_error) <= self.upright_angle
        is_stable = (
            abs(alpha_error) <= self.upright_angle
            and abs(alpha_dot) <= self.stable_alpha_dot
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
        reward = self.compute_reward(observation, action_value)

        theta_limit_reached = bool(abs(observation[0]) >= self.theta_limit)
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
                "cumulative_reward": self.episode_reward,
            }
        else:
            swing_up_success = None

        info = {
            "time": self.data.time,
            "requested_action": action_value,
            "applied_action": action_value,
            "requested_pwm": (
                action_value * 255.0 if self.actuator_map is not None else None
            ),
            "applied_pwm": (
                action_value * 255.0 if self.actuator_map is not None else None
            ),
            **control_info,
            "theta_limit_reached": theta_limit_reached,
            "safety_envelope_activated": theta_limit_reached,
            "is_upright": bool(is_upright),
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

    def compute_reward(self, state, action_value):
        theta = state[0]
        alpha = state[1]
        theta_dot = state[2]
        alpha_dot = state[3]

        w1 = self.reward_weights["upright"]
        w2 = self.reward_weights["theta"]
        w3 = self.reward_weights["theta_dot"]
        w4 = self.reward_weights["alpha_dot"]
        w5 = self.reward_weights["action"]

        reward = (
            w1 * np.cos(alpha)
            - w2 * theta**2
            - w3 * theta_dot**2
            - w4 * alpha_dot**2
            - w5 * action_value**2
        )

        return float(reward)

    def angle_to_upright(self, alpha):
        return np.arctan2(
            np.sin(alpha),
            np.cos(alpha),
        )
