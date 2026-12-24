from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest

import numpy as np

from training_utils import build_env


ROOT = Path(__file__).resolve().parent
V8_CONFIG = ROOT.parent / "v8_online_learning" / "seed_v8_step260000" / "config_v8_step260000.json"
DELAY_CONFIG = ROOT / "configs" / "sac_v8_delay_aware_unweighted_270k.json"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class V8DelayAwareUnweightedTests(unittest.TestCase):
    def test_delay_is_the_only_environment_change(self):
        v8 = read_json(V8_CONFIG)
        delay_aware = read_json(DELAY_CONFIG)

        self.assertEqual(delay_aware["model"], "hardware_supported_v3")
        self.assertEqual(delay_aware["model"], v8["model"])
        self.assertEqual(delay_aware["agent"], v8["agent"])
        self.assertEqual(delay_aware["training"], v8["training"])

        expected_environment = copy.deepcopy(v8["environment"])
        expected_environment["nominal_command_delay_steps"] = 2
        expected_environment["command_queue_observation_steps"] = 2
        self.assertEqual(delay_aware["environment"], expected_environment)

    def test_no_payload_plant_and_pending_command_observation(self):
        env = build_env(read_json(DELAY_CONFIG), evaluation=True)
        self.assertAlmostEqual(env.pendulum_mass, 0.020, places=9)
        self.assertAlmostEqual(env.pendulum_com_distance, 0.147, places=9)
        self.assertEqual(env.command_delay_steps, 2)
        self.assertEqual(env.command_queue_observation_steps, 2)
        self.assertEqual(env.observation_space.shape, (7,))

        state, _ = env.reset(seed=20261103)
        np.testing.assert_allclose(state[-2:], [0.0, 0.0], atol=0.0)

        state, _, _, _, info = env.step(np.array([0.4], dtype=np.float32))
        self.assertAlmostEqual(info["applied_action"], 0.0, places=7)
        np.testing.assert_allclose(state[-2:], [0.0, 0.4], atol=1e-7)

        state, _, _, _, info = env.step(np.array([-0.2], dtype=np.float32))
        self.assertAlmostEqual(info["applied_action"], 0.0, places=7)
        np.testing.assert_allclose(state[-2:], [0.4, -0.2], atol=1e-7)

        state, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
        self.assertAlmostEqual(info["applied_action"], 0.4, places=7)
        np.testing.assert_allclose(state[-2:], [-0.2, 0.0], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
