"""Unit tests for the common V20/V11 disturbance-pulse state machine."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULES = (
    load_module(
        "v20_disturbance",
        ROOT / "raspberry_pi_5_v20_disturbance" / "rpi5_controller_v20_disturbance.py",
    ),
    load_module(
        "v11_disturbance",
        ROOT / "raspberry_pi_5_v11_disturbance" / "rpi5_controller_v11_disturbance.py",
    ),
)


def config() -> dict:
    return {
        "control_hz": 100,
        "disturbance_test": {
            "enabled": True,
            "default_pulse_pwm": 20,
            "max_abs_pulse_pwm": 40,
            "pulse_duration_s": 0.10,
            "required_balanced_dwell_s": 0.50,
            "recovery_dwell_s": 0.50,
            "minimum_elapsed_s": 2.0,
            "start_alpha_deg": 10.0,
            "start_alpha_dot_deg_s": 20.0,
            "start_theta_deg": 120.0,
            "start_theta_dot_deg_s": 180.0,
            "abort_alpha_deg": 20.0,
            "abort_theta_deg": 130.0,
        },
    }


class DisturbanceProtocolTests(unittest.TestCase):
    def test_five_pulse_sequence_on_both_controllers(self):
        for module in MODULES:
            with self.subTest(module=module.__name__):
                settings = config()
                settings["disturbance_test"].update({
                    "default_pulse_pwm": 80,
                    "max_abs_pulse_pwm": 80,
                    "pulse_count": 5,
                    "output_mode": "fixed_override",
                })
                pulse = module.DisturbancePulse(
                    settings, enabled=True, pulse_pwm=80
                )
                commands = []
                elapsed = 2.0
                for _ in range(5):
                    for _ in range(50):
                        state = pulse.update(elapsed, 0.0, 0.0, 0.0, 0.0)
                        commands.append(state["disturbance_pwm_commanded"])
                        elapsed += 0.01
                    for _ in range(9):
                        state = pulse.update(elapsed, 0.0, 0.0, 0.0, 0.0)
                        commands.append(state["disturbance_pwm_commanded"])
                        elapsed += 0.01
                    for _ in range(50):
                        state = pulse.update(elapsed, 0.0, 0.0, 0.0, 0.0)
                        commands.append(state["disturbance_pwm_commanded"])
                        elapsed += 0.01

                self.assertEqual(commands.count(80), 50)
                self.assertEqual(pulse.pulses_started, 5)
                self.assertEqual(pulse.completed_pulses, 5)
                self.assertTrue(pulse.complete)
                self.assertTrue(pulse.recovered)

    def test_common_protocol_on_both_controllers(self):
        for module in MODULES:
            with self.subTest(module=module.__name__):
                pulse = module.DisturbancePulse(config(), enabled=True, pulse_pwm=20)
                commands = []
                for index in range(49):
                    state = pulse.update(2.0 + index / 100.0, 0.0, 0.0, 0.0, 0.0)
                    commands.append(state["disturbance_pwm_commanded"])
                self.assertFalse(pulse.started)
                state = pulse.update(2.49, 0.0, 0.0, 0.0, 0.0)
                commands.append(state["disturbance_pwm_commanded"])
                self.assertTrue(pulse.started)
                for index in range(9):
                    state = pulse.update(2.50 + index / 100.0, 0.0, 0.0, 0.0, 0.0)
                    commands.append(state["disturbance_pwm_commanded"])
                self.assertEqual(commands.count(20), 10)
                self.assertEqual(pulse.phase, "recovery")
                for index in range(50):
                    state = pulse.update(2.60 + index / 100.0, 0.0, 0.0, 0.0, 0.0)
                self.assertTrue(state["disturbance_recovered"])
                self.assertTrue(pulse.complete)
                self.assertFalse(pulse.balance_lost_after_pulse)

    def test_balance_loss_delays_recovery(self):
        for module in MODULES:
            with self.subTest(module=module.__name__):
                pulse = module.DisturbancePulse(config(), enabled=True, pulse_pwm=-20)
                for index in range(60):
                    pulse.update(2.0 + index / 100.0, 0.0, 0.0, 0.0, 0.0)
                state = pulse.update(2.61, 0.0, math.radians(15.0), 0.0, 0.0)
                self.assertTrue(state["disturbance_balance_lost"])
                self.assertFalse(state["disturbance_recovered"])

    def test_pulse_aborts_at_theta_bound(self):
        for module in MODULES:
            with self.subTest(module=module.__name__):
                pulse = module.DisturbancePulse(config(), enabled=True, pulse_pwm=20)
                for index in range(50):
                    pulse.update(2.0 + index / 100.0, 0.0, 0.0, 0.0, 0.0)
                self.assertTrue(pulse.started)
                state = pulse.update(
                    2.50, math.radians(131.0), 0.0, 0.0, 0.0
                )
                self.assertFalse(state["disturbance_active"])
                self.assertTrue(state["disturbance_aborted"])
                self.assertEqual(state["disturbance_abort_reason"], "theta_abort")

    def test_rejects_excessive_pulse(self):
        for module in MODULES:
            with self.subTest(module=module.__name__):
                with self.assertRaises(ValueError):
                    module.DisturbancePulse(config(), enabled=True, pulse_pwm=41)


if __name__ == "__main__":
    unittest.main()
