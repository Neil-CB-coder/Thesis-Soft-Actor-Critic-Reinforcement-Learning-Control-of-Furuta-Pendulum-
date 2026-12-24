import json
from pathlib import Path

import numpy as np

from training_utils import build_env, load_config


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "configs" / "sac_v14_domain_randomized_unweighted_300k.json"


def main():
    config = load_config(CONFIG_PATH)
    assert config["model"] == "v14_domain_randomized_unweighted"
    assert config["environment"]["command_queue_observation_steps"] == 0
    assert "validation" not in json.dumps(config).lower()

    env = build_env(config, evaluation=False)
    assert env.observation_space.shape == (5,)
    assert env.action_space.shape == (1,)
    ranges = config["environment"]["domain_randomization"]

    observed_strengths = []
    for index, progress in enumerate((0.1, 0.4, 0.8)):
        observation, info = env.reset(
            seed=202611151 + index,
            options={"training_progress": progress},
        )
        assert observation.shape == (5,)
        assert np.all(np.isfinite(observation))
        dynamics = info["episode_dynamics"]
        observed_strengths.append(dynamics["randomization_strength"])
        for key in (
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
        ):
            low, high = ranges[key]
            assert low <= dynamics[key] <= high, (key, dynamics[key])
        assert dynamics["theta_frictionloss_dynamic"] <= dynamics[
            "theta_frictionloss_static"
        ]
        assert dynamics["command_delay_steps"] in (0, 1, 2)
        for _ in range(25):
            observation, reward, terminated, truncated, step_info = env.step(
                env.action_space.sample()
            )
            assert np.all(np.isfinite(observation))
            assert np.isfinite(reward)
            if terminated or truncated:
                break

    assert observed_strengths == [0.25, 0.6, 1.0]
    env.close()

    evaluation_env = build_env(config, evaluation=True)
    observation, info = evaluation_env.reset(seed=1)
    assert observation.shape == (5,)
    assert info["episode_dynamics"]["randomization_strength"] == 0.0
    assert info["episode_dynamics"]["command_delay_steps"] == 1
    evaluation_env.close()
    print("V14 setup checks passed: five-state single SAC with bounded randomization")


if __name__ == "__main__":
    main()
