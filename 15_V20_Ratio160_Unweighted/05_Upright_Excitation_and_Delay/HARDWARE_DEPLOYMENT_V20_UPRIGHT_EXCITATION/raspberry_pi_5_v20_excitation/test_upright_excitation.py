import math
import unittest

from rpi5_controller_v20_excitation import UprightExcitation


def config():
    return {
        "upright_excitation": {
            "enabled": True,
            "amplitude_pwm": 6,
            "pulse_steps": 2,
            "rest_steps": 3,
            "dwell_steps": 3,
            "pattern": [1, -1],
            "start_alpha_deg": 6.0,
            "start_theta_deg": 30.0,
            "start_theta_dot_deg_s": 40.0,
            "start_alpha_dot_deg_s": 25.0,
            "abort_alpha_deg": 12.0,
            "abort_theta_deg": 45.0,
            "abort_theta_dot_deg_s": 120.0,
            "abort_alpha_dot_deg_s": 120.0,
        }
    }


class UprightExcitationTests(unittest.TestCase):
    def test_waits_for_contiguous_dwell_then_runs_one_shot_pattern(self):
        excitation = UprightExcitation(config(), enabled=True)
        outputs = []
        for _ in range(13):
            state = excitation.update(0.0, 0.0, 0.0, 0.0)
            outputs.append(state["excitation_pwm_commanded"])
        self.assertEqual(outputs, [0, 0, 6, 6, 0, 0, 0, -6, -6, 0, 0, 0, 0])
        self.assertTrue(excitation.complete)
        self.assertFalse(excitation.aborted)

    def test_dwell_resets_when_quiet_gate_is_lost(self):
        excitation = UprightExcitation(config(), enabled=True)
        excitation.update(0.0, 0.0, 0.0, 0.0)
        excitation.update(0.0, math.radians(7.0), 0.0, 0.0)
        first = excitation.update(0.0, 0.0, 0.0, 0.0)
        second = excitation.update(0.0, 0.0, 0.0, 0.0)
        third = excitation.update(0.0, 0.0, 0.0, 0.0)
        self.assertEqual(first["excitation_pwm_commanded"], 0)
        self.assertEqual(second["excitation_pwm_commanded"], 0)
        self.assertEqual(third["excitation_pwm_commanded"], 6)

    def test_unsafe_motion_aborts_and_never_restarts(self):
        excitation = UprightExcitation(config(), enabled=True)
        for _ in range(3):
            excitation.update(0.0, 0.0, 0.0, 0.0)
        aborted = excitation.update(0.0, math.radians(13.0), 0.0, 0.0)
        self.assertTrue(aborted["excitation_aborted"])
        self.assertEqual(aborted["excitation_abort_reason"], "alpha_abort")
        for _ in range(10):
            state = excitation.update(0.0, 0.0, 0.0, 0.0)
            self.assertEqual(state["excitation_pwm_commanded"], 0)
            self.assertTrue(state["excitation_aborted"])

    def test_disabled_mode_never_injects(self):
        excitation = UprightExcitation(config(), enabled=False)
        for _ in range(20):
            self.assertEqual(
                excitation.update(0.0, 0.0, 0.0, 0.0)[
                    "excitation_pwm_commanded"
                ],
                0,
            )


if __name__ == "__main__":
    unittest.main()
