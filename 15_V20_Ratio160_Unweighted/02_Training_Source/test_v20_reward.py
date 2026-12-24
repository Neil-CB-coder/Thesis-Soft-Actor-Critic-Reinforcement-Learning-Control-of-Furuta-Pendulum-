import unittest

import numpy as np
import torch

from networks import ActorNetwork
from replay_buffer import ReplayBuffer
from sac_agent import SACAgent
from train_sac import load_actor_state_compatible
from training_utils import build_agent, build_env, load_config


CONFIG = "configs/sac_v20_v18_tight45_anchored_refinement_15k.json"


class V20RewardTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(CONFIG)
        self.env = build_env(self.config)
        self.env.previous_requested_action = 0.0
        self.env.previous_reward_theta = 0.0

    def tearDown(self):
        self.env.close()

    def test_energy_reward_is_gated_out_near_upright(self):
        upright = np.asarray([0.0, 0.0, 0.0, 0.0], dtype=float)
        self.env.previous_reward_energy_error = 0.0
        _, components = self.env.compute_reward(
            upright, 0.0, True, True, capture_active=True
        )
        self.assertAlmostEqual(components["energy"], 0.0, places=12)

        downward = np.asarray([0.0, np.pi, 0.0, 0.0], dtype=float)
        self.env.previous_reward_energy_error = 2.0
        _, components = self.env.compute_reward(
            downward, 0.0, False, False
        )
        self.assertGreater(components["energy"], 0.0)

    def test_energy_progress_rewards_early_energy_injection(self):
        state = np.asarray([0.0, np.pi, 0.0, 3.0], dtype=float)
        current_error = self.env._normalized_energy_error(state[1], state[3])
        self.env.previous_reward_energy_error = current_error + 0.1
        _, components = self.env.compute_reward(state, 0.5, False, False)
        self.assertGreater(components["energy_progress"], 0.0)

    def test_capture_event_and_loss_are_separate_signals(self):
        upright = np.asarray([0.0, 0.0, 0.0, 0.0], dtype=float)
        self.env.previous_reward_energy_error = 0.0
        _, captured = self.env.compute_reward(
            upright,
            0.0,
            True,
            True,
            capture_active=True,
            capture_event=True,
        )
        _, lost = self.env.compute_reward(
            upright,
            0.0,
            False,
            False,
            capture_loss_event=True,
        )
        self.assertGreater(captured["capture_event_bonus"], 0.0)
        self.assertLess(lost["capture_loss"], 0.0)

    def test_outward_tip_motion_is_penalized_and_recovery_rewarded(self):
        alpha = np.deg2rad(20.0)
        outward = np.asarray([0.0, alpha, 0.0, np.deg2rad(100.0)])
        inward = np.asarray([0.0, alpha, 0.0, np.deg2rad(-100.0)])
        self.env.previous_reward_energy_error = self.env._normalized_energy_error(
            outward[1], outward[3]
        )
        _, outward_components = self.env.compute_reward(
            outward, 0.0, False, False
        )
        self.env.previous_reward_energy_error = self.env._normalized_energy_error(
            inward[1], inward[3]
        )
        _, inward_components = self.env.compute_reward(
            inward, 0.0, False, False
        )
        self.assertLess(outward_components["incipient_fall"], 0.0)
        self.assertEqual(outward_components["incipient_recovery"], 0.0)
        self.assertGreater(inward_components["incipient_recovery"], 0.0)
        self.assertEqual(inward_components["incipient_fall"], 0.0)

    def test_reward_remains_reflection_symmetric(self):
        state = np.asarray([0.4, 0.2, 0.3, 0.5], dtype=float)
        mirrored = -state
        energy_error = self.env._normalized_energy_error(state[1], state[3])
        self.env.previous_reward_energy_error = energy_error + 0.02
        self.env.previous_reward_theta = 0.5
        self.env.previous_requested_action = 0.1
        reward, components = self.env.compute_reward(
            state, 0.2, False, False
        )
        self.env.previous_reward_energy_error = energy_error + 0.02
        self.env.previous_reward_theta = -0.5
        self.env.previous_requested_action = -0.1
        mirrored_reward, mirrored_components = self.env.compute_reward(
            mirrored, -0.2, False, False
        )
        self.assertAlmostEqual(reward, mirrored_reward, places=10)
        for name in components:
            self.assertAlmostEqual(
                components[name], mirrored_components[name], places=10
            )

    def test_fall_recovery_initialization_modes_exist(self):
        initialization = self.config["environment"]["initialization"]
        self.assertIn("incipient_negative", initialization["alpha_ranges_deg"])
        self.assertIn("incipient_positive", initialization["alpha_ranges_deg"])

    def test_noise_consistency_regularizer_receives_upright_samples(self):
        config = load_config(CONFIG)
        config["agent"].update(
            {
                "actor_noise_consistency_weight": 1.0,
                "actor_noise_consistency_upright_angle_deg": 30.0,
                "actor_noise_theta_std": 0.01,
                "actor_noise_alpha_rad_std": 0.01,
                "actor_noise_theta_dot_std": 0.01,
                "actor_noise_alpha_dot_std": 0.01,
            }
        )
        agent = build_agent(self.env, config)
        agent.set_actor_anchor()
        replay = ReplayBuffer(512, seed=20)
        rng = np.random.default_rng(21)
        for _ in range(300):
            alpha = rng.uniform(-0.15, 0.15)
            state = np.asarray(
                [
                    rng.uniform(-0.2, 0.2),
                    np.sin(alpha),
                    np.cos(alpha),
                    rng.uniform(-0.05, 0.05),
                    rng.uniform(-0.05, 0.05),
                ],
                dtype=np.float32,
            )
            replay.add(state, np.asarray([0.0]), 1.0, state, False)
        losses = agent.update(replay, 128, update_actor=True)
        self.assertGreater(losses["actor_noise_consistency_samples"], 0)
        self.assertGreaterEqual(losses["actor_noise_consistency_loss"], 0.0)
        self.assertTrue(all(np.isfinite(value) for value in losses.values()))

    def test_negative_noise_consistency_weight_is_rejected(self):
        with self.assertRaises(ValueError):
            SACAgent(
                state_dim=5,
                action_dim=1,
                actor_noise_consistency_weight=-1.0,
            )

    def test_actor_input_expansion_preserves_original_policy(self):
        source = ActorNetwork(state_dim=5, action_dim=1)
        expanded = ActorNetwork(state_dim=6, action_dim=1)
        added = load_actor_state_compatible(expanded, source.state_dict())
        self.assertEqual(added, 1)
        states = torch.randn(32, 5)
        expanded_states = torch.cat(
            [states, torch.randn(32, 1)], dim=1
        )
        with torch.no_grad():
            source_action = source.sample(states)[2]
            expanded_action = expanded.sample(expanded_states)[2]
        torch.testing.assert_close(source_action, expanded_action)

    def test_center_target_regularizer_receives_calm_displaced_samples(self):
        config = load_config(CONFIG)
        config["agent"].update(
            {
                "actor_center_target_weight": 5.0,
                "actor_center_target_gain": 0.25,
                "actor_centering_upright_angle_deg": 20.0,
                "actor_centering_theta_min_normalized": 0.03,
                "actor_centering_theta_dot_max_normalized": 0.15,
                "actor_centering_alpha_dot_max_normalized": 0.15,
            }
        )
        agent = build_agent(self.env, config)
        agent.set_actor_anchor()
        replay = ReplayBuffer(512, seed=22)
        for index in range(300):
            theta = 0.15 if index % 2 else -0.15
            state = np.asarray(
                [theta, 0.0, 1.0, 0.01, -0.01], dtype=np.float32
            )
            replay.add(state, np.asarray([0.0]), 1.0, state, False)
        losses = agent.update(replay, 128, update_actor=True)
        self.assertGreater(losses["actor_center_target_samples"], 0)
        self.assertGreater(losses["actor_center_target_loss"], 0.0)

    def test_action_hold_regularizer_uses_pending_command(self):
        config = load_config(CONFIG)
        config["environment"]["command_queue_observation_steps"] = 1
        config["agent"].update(
            {
                "actor_action_hold_weight": 5.0,
                "actor_action_hold_upright_angle_deg": 30.0,
                "actor_action_hold_theta_dot_max_normalized": 0.1,
                "actor_action_hold_alpha_dot_max_normalized": 0.1,
            }
        )
        env = build_env(config)
        agent = build_agent(env, config)
        agent.set_actor_anchor()
        replay = ReplayBuffer(512, seed=23)
        for index in range(300):
            pending = 0.2 if index % 2 else -0.2
            state = np.asarray(
                [0.1, 0.0, 1.0, 0.01, -0.01, pending],
                dtype=np.float32,
            )
            replay.add(state, np.asarray([pending]), 1.0, state, False)
        losses = agent.update(replay, 128, update_actor=True)
        self.assertGreater(losses["actor_action_hold_samples"], 0)
        self.assertGreater(losses["actor_action_hold_loss"], 0.0)
        env.close()

    def test_configurable_policy_interval(self):
        config = load_config(CONFIG)
        config["environment"]["frame_skip"] = 10
        env = build_env(config)
        self.assertAlmostEqual(env.control_dt, env.physics_dt * 10)
        env.close()


if __name__ == "__main__":
    unittest.main()
