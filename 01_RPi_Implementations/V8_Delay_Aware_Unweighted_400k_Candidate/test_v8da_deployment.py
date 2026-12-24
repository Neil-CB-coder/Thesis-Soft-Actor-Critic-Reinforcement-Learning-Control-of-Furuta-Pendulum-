"""Self-contained desktop checks for the delay-aware V8 RPi candidate."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parent
RPI = ROOT / "raspberry_pi_5_v8_delay_aware"
sys.path.insert(0, str(RPI))

import rpi5_controller_v8_delay_aware as controller  # noqa: E402


class V8DelayAwareDeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actor_path = RPI / "actor_v8_delay_aware_step400000.npz"

    def test_all_configs_validate(self):
        configs = sorted(RPI.glob("config_v8da_*.json"))
        self.assertEqual(len(configs), 4)
        for path in configs:
            with self.subTest(config=path.name):
                config = controller.load_config(path)
                self.assertEqual(
                    config["deployment_policy_version"],
                    "V8_DELAY_AWARE_UNWEIGHTED_400K_CANDIDATE",
                )
                self.assertLess(
                    config["theta_guard_warning_deg"],
                    config["software_theta_limit_deg"],
                )
                self.assertLess(
                    config["software_theta_limit_deg"],
                    config["firmware_theta_limit_deg"],
                )

    def test_actor_metadata_and_queue_order(self):
        metadata = json.loads(
            self.actor_path.with_suffix(".json").read_text(encoding="utf-8")
        )
        self.assertEqual(metadata["checkpoint_step"], 400000)
        self.assertEqual(metadata["nominal_command_delay_steps"], 2)
        self.assertEqual(metadata["command_queue_observation_steps"], 2)
        training_config = {"environment": metadata}
        observation = controller.policy_observation(
            0.0, np.pi, 0.0, 0.0, training_config, [-0.25, 0.75]
        )
        np.testing.assert_allclose(
            observation,
            np.asarray([0.0, 0.0, -1.0, 0.0, 0.0, -0.25, 0.75]),
            atol=1e-6,
        )

    def test_actor_loads_and_is_finite(self):
        actor, training_config, step = controller.load_actor(self.actor_path)
        self.assertEqual(step, 400000)
        observation = controller.policy_observation(
            0.0, np.pi, 0.0, 0.0, training_config, [0.0, 0.0]
        )
        action = actor.select_action(observation)
        self.assertTrue(np.isfinite(action))
        self.assertGreaterEqual(action, -1.0)
        self.assertLessEqual(action, 1.0)


if __name__ == "__main__":
    unittest.main()
