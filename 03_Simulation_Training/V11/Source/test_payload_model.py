from __future__ import annotations

import json
import math
from pathlib import Path
import unittest

import mujoco
import numpy as np

from training_utils import build_env


ROOT = Path(__file__).resolve().parent
ONLINE_ROOT = ROOT.parent / "v8_online_learning"


def load_config(name: str) -> dict:
    path = ONLINE_ROOT / "simulation_configs" / name
    return json.loads(path.read_text(encoding="utf-8"))


class PayloadModelTests(unittest.TestCase):
    def test_payload_rigid_body_properties(self):
        nominal = build_env(
            load_config("v8_nominal_hardware_envelope_100deg.json"),
            evaluation=True,
        )
        payload = build_env(
            load_config("v8_payload_50g_r250mm_hardware_envelope_100deg.json"),
            evaluation=True,
        )
        self.assertAlmostEqual(nominal.pendulum_mass, 0.020, places=9)
        self.assertAlmostEqual(nominal.pendulum_com_distance, 0.147, places=9)
        self.assertAlmostEqual(nominal.pendulum_hinge_inertia, 0.00057624, places=10)
        self.assertAlmostEqual(payload.pendulum_mass, 0.070, places=9)
        self.assertAlmostEqual(
            payload.pendulum_com_distance, 0.220571428571429, places=9
        )
        self.assertAlmostEqual(payload.pendulum_hinge_inertia, 0.00370124, places=10)
        self.assertGreater(
            payload.pendulum_hinge_inertia,
            6.0 * nominal.pendulum_hinge_inertia,
        )

    def test_hardware_limit_is_separate_from_policy_observation_scale(self):
        payload = build_env(
            load_config("v8_payload_50g_r250mm_hardware_envelope_100deg.json"),
            evaluation=True,
        )
        payload.data.qpos[0] = math.radians(50.0)
        payload.data.qpos[1] = math.pi
        mujoco.mj_forward(payload.model, payload.data)
        state = payload.get_state()
        self.assertAlmostEqual(math.degrees(payload.theta_limit), 100.0, places=9)
        self.assertAlmostEqual(
            math.degrees(payload.observation_theta_scale), 155.0, places=9
        )
        self.assertAlmostEqual(float(state[0]), 50.0 / 155.0, places=6)

    def test_fitted_payload_model_and_delay_are_selected(self):
        fitted = build_env(
            load_config(
                "v8_payload_50g_r250mm_fitted_hardware_envelope_100deg.json"
            ),
            evaluation=True,
        )
        positive = int(fitted.model.actuator("arm_motor_positive").id)
        negative = int(fitted.model.actuator("arm_motor_negative").id)
        self.assertAlmostEqual(
            float(fitted.model.actuator_gear[positive, 0]),
            0.7844480027204053,
            places=12,
        )
        self.assertAlmostEqual(
            float(fitted.model.actuator_gear[negative, 0]),
            0.8185347505305083,
            places=12,
        )
        self.assertEqual(fitted.command_delay_steps, 2)
        self.assertAlmostEqual(fitted.pendulum_mass, 0.070, places=9)

    def test_soft_training_limit_does_not_change_observation_scaling(self):
        training = build_env(
            load_config("v8_payload_50g_r250mm_fitted_training_170deg.json"),
            evaluation=False,
        )
        self.assertAlmostEqual(math.degrees(training.theta_limit), 170.0, places=9)
        self.assertAlmostEqual(
            math.degrees(training.observation_theta_scale), 155.0, places=9
        )
        self.assertAlmostEqual(math.degrees(training.theta_guard), 100.0, places=9)

    def test_delay_aware_observation_reports_pending_commands_in_order(self):
        config = load_config(
            "v8_payload_50g_r250mm_fitted_hardware_envelope_100deg.json"
        )
        config["environment"]["command_queue_observation_steps"] = 2
        env = build_env(config, evaluation=True)
        state, _ = env.reset(seed=20261102)
        self.assertEqual(env.observation_space.shape, (7,))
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
