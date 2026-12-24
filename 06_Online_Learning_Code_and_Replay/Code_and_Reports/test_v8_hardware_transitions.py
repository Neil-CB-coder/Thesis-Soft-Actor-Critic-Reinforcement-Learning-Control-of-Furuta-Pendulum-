"""Focused tests for V8 hardware transition reconstruction."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from v8_hardware_transitions import V8Semantics, convert_episode


class TransitionTests(unittest.TestCase):
    def setUp(self):
        test_temp_root = Path(__file__).resolve().parent / ".test_tmp"
        test_temp_root.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=test_temp_root)
        root = Path(self.temp.name)
        config = {
            "environment": {
                "theta_limit_deg": 155.0,
                "theta_limit_penalty": 750.0,
                "theta_guard_deg": 130.0,
                "theta_guard_penalty_weight": 3.0,
                "theta_velocity_scale_deg_s": 400.0,
                "alpha_velocity_scale_deg_s": 800.0,
                "reward_weights": {
                    "angle": 1.0,
                    "energy": 0.35,
                    "upright_bonus": 1.5,
                    "stable_bonus": 2.0,
                    "theta": 0.015,
                    "theta_dot": 0.0005,
                    "alpha_dot": 0.0001,
                    "action": 0.0005,
                },
            }
        }
        self.config = root / "config.json"
        self.config.write_text(json.dumps(config), encoding="utf-8")
        self.xml = root / "model.xml"
        self.xml.write_text(
            '<mujoco><option gravity="0 0 -9.81"/><worldbody>'
            '<body name="pendulum"><joint name="alpha" axis="1 0 0"/>'
            '<inertial pos="0 0 -0.147" mass="0.020" '
            'diaginertia="0.000144060 0.000144060 0.000000100"/>'
            '</body></worldbody></mujoco>',
            encoding="utf-8",
        )
        self.semantics = V8Semantics.from_files(self.config, self.xml)

    def tearDown(self):
        self.temp.cleanup()

    def test_observation_and_terminal_surrogate(self):
        root = Path(self.temp.name)
        path = root / "commissioning_test.csv"
        fields = [
            "theta_rad", "alpha_rad", "theta_dot_rad_s", "alpha_dot_rad_s",
            "policy_alpha_sign", "policy_alpha_rad", "policy_alpha_dot_rad_s",
            "policy_action", "command_action", "requested_pwm", "applied_pwm",
        ]
        rows = [
            [0.0, math.pi, 0.0, 0.0, 1.0, math.pi, 0.0, 0.5, 0.5, 128, 0],
            [0.1, 0.0, 0.2, 0.1, 1.0, 0.0, 0.1, -0.2, -0.2, -51, 128],
            [0.2, 0.05, 0.3, 0.2, 1.0, 0.05, 0.2, 0.1, 0.1, 26, -51],
        ]
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(rows)
        arrays, summary = convert_episode(
            path,
            self.semantics,
            "nominal",
            assumed_termination_reason="software_theta_limit",
        )
        self.assertEqual(arrays["states"].shape, (2, 5))
        np.testing.assert_allclose(arrays["states"][0, 1:3], [0.0, -1.0], atol=1e-6)
        self.assertFalse(bool(arrays["dones"][0]))
        self.assertTrue(bool(arrays["dones"][1]))
        self.assertLess(float(arrays["rewards"][1]), -740.0)
        self.assertEqual(summary["requested_to_next_applied_exact_pct"], 100.0)

    def test_logged_terminal_observation_is_not_a_surrogate(self):
        root = Path(self.temp.name)
        path = root / "commissioning_exact.csv"
        fields = [
            "theta_rad", "alpha_rad", "theta_dot_rad_s", "alpha_dot_rad_s",
            "policy_alpha_sign", "policy_alpha_rad", "policy_alpha_dot_rad_s",
            "policy_action", "command_action", "requested_pwm", "applied_pwm",
            "terminal_event", "termination_reason",
        ]
        rows = [
            [0.0, math.pi, 0.0, 0.0, 1.0, math.pi, 0.0,
             0.5, 0.5, 128, 0, False, ""],
            [0.1, 0.0, 0.2, 0.1, 1.0, 0.0, 0.1,
             -0.2, -0.2, -51, 128, False, ""],
            [1.8, 0.05, 0.3, 0.2, 1.0, 0.05, 0.2,
             "", "", 0, -51, True, "software_theta_limit"],
        ]
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(rows)
        path.with_suffix(".json").write_text(
            json.dumps({"termination_reason": "software_theta_limit"}),
            encoding="utf-8",
        )
        arrays, summary = convert_episode(path, self.semantics, "nominal")
        self.assertTrue(bool(arrays["dones"][-1]))
        self.assertFalse(bool(arrays["terminal_surrogates"][-1]))
        self.assertFalse(summary["terminal_observation_missing"])

    def test_observation_reward_reconstruction_and_hardware_guard(self):
        row = {
            "theta_rad": str(math.radians(90.0)),
            "alpha_rad": "0.15",
            "theta_dot_rad_s": "0.2",
            "alpha_dot_rad_s": "-0.3",
            "policy_alpha_sign": "1.0",
            "policy_alpha_rad": "0.15",
            "policy_alpha_dot_rad_s": "-0.3",
        }
        action = 0.4
        observation = self.semantics.observation(row)
        row_reward, row_components = self.semantics.reward(row, action)
        reconstructed, reconstructed_components = (
            self.semantics.reward_from_observation(observation, action)
        )
        self.assertAlmostEqual(row_reward, reconstructed, places=6)
        self.assertAlmostEqual(
            row_components["theta_guard"],
            reconstructed_components["theta_guard"],
            places=6,
        )
        aligned, aligned_components = self.semantics.reward_from_observation(
            observation,
            action,
            theta_guard_deg=75.0,
            theta_guard_limit_deg=100.0,
        )
        self.assertLess(aligned, reconstructed)
        self.assertLess(aligned_components["theta_guard"], 0.0)

    def test_upright_gated_theta_centering_fades_during_swing_up(self):
        theta_normalized = 100.0 / 155.0
        upright = np.asarray([theta_normalized, 0.0, 1.0, 0.0, 0.0])
        downward = np.asarray([theta_normalized, 0.0, -1.0, 0.0, 0.0])
        _, upright_components = self.semantics.reward_from_observation(
            upright,
            0.0,
            upright_theta_center_weight=2.0,
            upright_theta_center_sigma_deg=20.0,
            upright_theta_center_limit_deg=100.0,
        )
        _, downward_components = self.semantics.reward_from_observation(
            downward,
            0.0,
            upright_theta_center_weight=2.0,
            upright_theta_center_sigma_deg=20.0,
            upright_theta_center_limit_deg=100.0,
        )
        self.assertAlmostEqual(
            upright_components["upright_theta_center"], -2.0, places=5
        )
        self.assertGreater(
            downward_components["upright_theta_center"], -1e-12
        )

    def test_unapplied_command_uses_actual_next_pwm(self):
        root = Path(self.temp.name)
        path = root / "commissioning_unapplied.csv"
        fields = [
            "theta_rad", "alpha_rad", "theta_dot_rad_s", "alpha_dot_rad_s",
            "policy_action", "command_action", "requested_pwm", "applied_pwm",
        ]
        rows = [
            [0.0, math.pi, 0.0, 0.0, -0.9, -0.9, -230, 0],
            [0.0, math.pi, 0.0, 0.0, -0.8, -0.8, -204, 0],
            [0.1, math.pi, 0.1, 0.0, 0.0, 0.0, 0, -204],
        ]
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(rows)
        arrays, summary = convert_episode(
            path,
            self.semantics,
            "payload",
            assumed_termination_reason="duration_complete",
        )
        self.assertEqual(float(arrays["actions"][0, 0]), 0.0)
        self.assertAlmostEqual(
            float(arrays["actions"][1, 0]), -204.0 / 255.0, places=6
        )
        self.assertEqual(summary["actual_applied_action_substitution_count"], 1)


if __name__ == "__main__":
    unittest.main()

