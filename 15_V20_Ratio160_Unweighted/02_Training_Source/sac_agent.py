import copy
import numpy as np
import torch
import torch.nn.functional as F

from networks import ActorNetwork, CriticNetwork
from symmetry import mirror_observation_tensor


class SACAgent:
    def __init__(
        self,
        state_dim=4,
        action_dim=1,
        action_low=-0.1,
        action_high=0.1,
        hidden_dim=256,
        learning_rate=3e-4,
        actor_learning_rate=None,
        critic_learning_rate=None,
        gamma=0.99,
        tau=0.005,
        alpha_learning_rate=3e-4,
        actor_q_scale=1.0,
        actor_sac_weight=1.0,
        actor_anchor_weight=0.0,
        actor_anchor_max_mse=None,
        actor_anchor_upright_weight=None,
        actor_anchor_swing_weight=None,
        actor_anchor_upright_angle_deg=30.0,
        actor_symmetry_weight=0.0,
        actor_symmetry_upright_angle_deg=30.0,
        actor_centering_weight=0.0,
        actor_centering_upright_angle_deg=20.0,
        actor_centering_theta_min_normalized=0.03,
        actor_centering_theta_dot_max_normalized=0.10,
        actor_centering_alpha_dot_max_normalized=0.10,
        actor_noise_consistency_weight=0.0,
        actor_noise_consistency_upright_angle_deg=30.0,
        actor_noise_theta_std=0.0,
        actor_noise_alpha_rad_std=0.0,
        actor_noise_theta_dot_std=0.0,
        actor_noise_alpha_dot_std=0.0,
        actor_center_target_weight=0.0,
        actor_center_target_gain=0.0,
        actor_action_hold_weight=0.0,
        actor_action_hold_upright_angle_deg=30.0,
        actor_action_hold_theta_dot_max_normalized=1.0,
        actor_action_hold_alpha_dot_max_normalized=1.0,
    ):
        # Device
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # SAC hyperparameters
        self.gamma = gamma
        self.tau = tau
        self.actor_q_scale = float(actor_q_scale)
        if self.actor_q_scale <= 0.0:
            raise ValueError("actor_q_scale must be positive")
        self.actor_sac_weight = float(actor_sac_weight)
        if self.actor_sac_weight < 0.0:
            raise ValueError("actor_sac_weight cannot be negative")
        self.actor_anchor_weight = float(actor_anchor_weight)
        if self.actor_anchor_weight < 0.0:
            raise ValueError("actor_anchor_weight cannot be negative")
        self.actor_anchor_max_mse = (
            None
            if actor_anchor_max_mse is None
            else float(actor_anchor_max_mse)
        )
        if (
            self.actor_anchor_max_mse is not None
            and self.actor_anchor_max_mse <= 0.0
        ):
            raise ValueError("actor_anchor_max_mse must be positive")
        self.actor_anchor = None
        self.actor_anchor_upright_weight = float(
            actor_anchor_weight
            if actor_anchor_upright_weight is None
            else actor_anchor_upright_weight
        )
        self.actor_anchor_swing_weight = float(
            actor_anchor_weight
            if actor_anchor_swing_weight is None
            else actor_anchor_swing_weight
        )
        if (
            self.actor_anchor_upright_weight < 0.0
            or self.actor_anchor_swing_weight < 0.0
        ):
            raise ValueError("conditional actor anchor weights cannot be negative")
        self.actor_anchor_upright_angle_deg = float(
            actor_anchor_upright_angle_deg
        )
        if not 0.0 < self.actor_anchor_upright_angle_deg < 180.0:
            raise ValueError("actor_anchor_upright_angle_deg must be in (0, 180)")
        self.actor_anchor_upright_cosine = float(
            np.cos(np.deg2rad(self.actor_anchor_upright_angle_deg))
        )
        self.actor_symmetry_weight = float(actor_symmetry_weight)
        self.actor_symmetry_upright_angle_deg = float(
            actor_symmetry_upright_angle_deg
        )
        self.actor_centering_weight = float(actor_centering_weight)
        self.actor_centering_upright_angle_deg = float(
            actor_centering_upright_angle_deg
        )
        self.actor_centering_theta_min_normalized = float(
            actor_centering_theta_min_normalized
        )
        self.actor_centering_theta_dot_max_normalized = float(
            actor_centering_theta_dot_max_normalized
        )
        self.actor_centering_alpha_dot_max_normalized = float(
            actor_centering_alpha_dot_max_normalized
        )
        self.actor_noise_consistency_weight = float(
            actor_noise_consistency_weight
        )
        self.actor_noise_consistency_upright_angle_deg = float(
            actor_noise_consistency_upright_angle_deg
        )
        self.actor_noise_theta_std = float(actor_noise_theta_std)
        self.actor_noise_alpha_rad_std = float(actor_noise_alpha_rad_std)
        self.actor_noise_theta_dot_std = float(actor_noise_theta_dot_std)
        self.actor_noise_alpha_dot_std = float(actor_noise_alpha_dot_std)
        self.actor_center_target_weight = float(actor_center_target_weight)
        self.actor_center_target_gain = float(actor_center_target_gain)
        self.actor_action_hold_weight = float(actor_action_hold_weight)
        self.actor_action_hold_upright_angle_deg = float(
            actor_action_hold_upright_angle_deg
        )
        self.actor_action_hold_theta_dot_max_normalized = float(
            actor_action_hold_theta_dot_max_normalized
        )
        self.actor_action_hold_alpha_dot_max_normalized = float(
            actor_action_hold_alpha_dot_max_normalized
        )
        if self.actor_symmetry_weight < 0.0 or self.actor_centering_weight < 0.0:
            raise ValueError("actor symmetry/centering weights cannot be negative")
        if self.actor_noise_consistency_weight < 0.0:
            raise ValueError("actor noise consistency weight cannot be negative")
        if self.actor_center_target_weight < 0.0:
            raise ValueError("actor center target weight cannot be negative")
        if self.actor_center_target_gain < 0.0:
            raise ValueError("actor center target gain cannot be negative")
        if self.actor_action_hold_weight < 0.0:
            raise ValueError("actor action hold weight cannot be negative")
        if not 0.0 < self.actor_action_hold_upright_angle_deg < 180.0:
            raise ValueError(
                "actor action hold upright angle must be in (0, 180)"
            )
        if (
            self.actor_action_hold_theta_dot_max_normalized < 0.0
            or self.actor_action_hold_alpha_dot_max_normalized < 0.0
        ):
            raise ValueError("actor action hold velocity limits cannot be negative")
        for name, value in (
            ("actor_symmetry_upright_angle_deg", self.actor_symmetry_upright_angle_deg),
            ("actor_centering_upright_angle_deg", self.actor_centering_upright_angle_deg),
            (
                "actor_noise_consistency_upright_angle_deg",
                self.actor_noise_consistency_upright_angle_deg,
            ),
        ):
            if not 0.0 < value < 180.0:
                raise ValueError(f"{name} must be in (0, 180)")
        for name, value in (
            ("actor_centering_theta_min_normalized", self.actor_centering_theta_min_normalized),
            ("actor_centering_theta_dot_max_normalized", self.actor_centering_theta_dot_max_normalized),
            ("actor_centering_alpha_dot_max_normalized", self.actor_centering_alpha_dot_max_normalized),
            ("actor_noise_theta_std", self.actor_noise_theta_std),
            ("actor_noise_alpha_rad_std", self.actor_noise_alpha_rad_std),
            ("actor_noise_theta_dot_std", self.actor_noise_theta_dot_std),
            ("actor_noise_alpha_dot_std", self.actor_noise_alpha_dot_std),
        ):
            if value < 0.0:
                raise ValueError(f"{name} cannot be negative")
        self.actor_symmetry_upright_cosine = float(
            np.cos(np.deg2rad(self.actor_symmetry_upright_angle_deg))
        )
        self.actor_centering_upright_cosine = float(
            np.cos(np.deg2rad(self.actor_centering_upright_angle_deg))
        )
        self.actor_noise_consistency_upright_cosine = float(
            np.cos(
                np.deg2rad(self.actor_noise_consistency_upright_angle_deg)
            )
        )
        self.actor_action_hold_upright_cosine = float(
            np.cos(np.deg2rad(self.actor_action_hold_upright_angle_deg))
        )

        # Automatic entropy temperature tuning
        self.target_entropy = -float(action_dim)

        self.log_alpha = torch.zeros(
            1,
            requires_grad=True,
            device=self.device,
        )

        self.alpha_optimizer = torch.optim.Adam(
            [self.log_alpha],
            lr=alpha_learning_rate,
        )

        # Actor
        self.actor = ActorNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            action_low=action_low,
            action_high=action_high,
        ).to(self.device)

        # Twin critics
        self.critic_1 = CriticNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
        ).to(self.device)

        self.critic_2 = CriticNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
        ).to(self.device)

        # Target critics
        self.target_critic_1 = copy.deepcopy(
            self.critic_1
        )

        self.target_critic_2 = copy.deepcopy(
            self.critic_2
        )
        self.target_critic_1.requires_grad_(False)
        self.target_critic_2.requires_grad_(False)

        # Optimizers
        actor_learning_rate = (
            learning_rate
            if actor_learning_rate is None
            else float(actor_learning_rate)
        )
        critic_learning_rate = (
            learning_rate
            if critic_learning_rate is None
            else float(critic_learning_rate)
        )
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=actor_learning_rate,
        )

        self.critic_1_optimizer = torch.optim.Adam(
            self.critic_1.parameters(),
            lr=critic_learning_rate,
        )

        self.critic_2_optimizer = torch.optim.Adam(
            self.critic_2.parameters(),
            lr=critic_learning_rate,
        )

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def select_action(self, state, evaluate=False):
        state_tensor = torch.as_tensor(
            np.asarray(state, dtype=np.float32),
            device=self.device,
        ).unsqueeze(0)
        with torch.no_grad():
            sampled_action, _, mean_action = self.actor.sample(state_tensor)
            action = mean_action if evaluate else sampled_action
        return action.cpu().numpy()[0]

    def set_actor_anchor(self):
        """Freeze a reference copy of the current policy for conservative tuning."""
        self.actor_anchor = copy.deepcopy(self.actor).to(self.device)
        self.actor_anchor.eval()
        self.actor_anchor.requires_grad_(False)

    @property
    def uses_actor_anchor(self):
        return bool(
            self.actor_anchor_upright_weight > 0.0
            or self.actor_anchor_swing_weight > 0.0
            or self.actor_anchor_max_mse is not None
        )

    def _actor_anchor_regions(self, states):
        """Return upright and swing masks from five-state observations."""
        if states.shape[1] < 3:
            raise ValueError("conditional actor anchoring requires sin/cos alpha")
        upright = states[:, 2:3] >= self.actor_anchor_upright_cosine
        return upright, ~upright

    def _project_actor_to_anchor(self, states):
        """Project parameter drift until batch action MSE satisfies the limit."""
        if self.actor_anchor_max_mse is None:
            return 1.0, 0.0
        if self.actor_anchor is None:
            raise RuntimeError(
                "actor_anchor_max_mse is set but no actor anchor was set"
            )
        with torch.no_grad():
            _, _, anchor_actions = self.actor_anchor.sample(states)
            _, _, current_actions = self.actor.sample(states)
            current_mse = float(
                F.mse_loss(current_actions, anchor_actions).item()
            )
            if current_mse <= self.actor_anchor_max_mse:
                return 1.0, current_mse

            current_parameters = [
                parameter.detach().clone() for parameter in self.actor.parameters()
            ]
            anchor_parameters = list(self.actor_anchor.parameters())
            low = 0.0
            high = 1.0
            for _ in range(16):
                scale = 0.5 * (low + high)
                for parameter, current, anchor in zip(
                    self.actor.parameters(),
                    current_parameters,
                    anchor_parameters,
                ):
                    parameter.copy_(anchor + scale * (current - anchor))
                _, _, candidate_actions = self.actor.sample(states)
                candidate_mse = float(
                    F.mse_loss(candidate_actions, anchor_actions).item()
                )
                if candidate_mse <= self.actor_anchor_max_mse:
                    low = scale
                else:
                    high = scale

            for parameter, current, anchor in zip(
                self.actor.parameters(),
                current_parameters,
                anchor_parameters,
            ):
                parameter.copy_(anchor + low * (current - anchor))
            _, _, projected_actions = self.actor.sample(states)
            projected_mse = float(
                F.mse_loss(projected_actions, anchor_actions).item()
            )
        return low, projected_mse

    def update(self, replay_buffer, batch_size, update_actor=True):
        states, actions, rewards, next_states, dones = replay_buffer.sample(
            batch_size
        )
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(
            rewards, dtype=torch.float32, device=self.device
        ).unsqueeze(1)
        next_states = torch.as_tensor(
            next_states, dtype=torch.float32, device=self.device
        )
        dones = torch.as_tensor(
            dones, dtype=torch.float32, device=self.device
        ).unsqueeze(1)

        with torch.no_grad():
            next_actions, next_log_probs, _ = self.actor.sample(next_states)
            target_q = torch.minimum(
                self.target_critic_1(next_states, next_actions),
                self.target_critic_2(next_states, next_actions),
            )
            target_q = rewards + self.gamma * (1.0 - dones) * (
                target_q - self.alpha.detach() * next_log_probs
            )

        critic_1_loss = F.mse_loss(self.critic_1(states, actions), target_q)
        critic_2_loss = F.mse_loss(self.critic_2(states, actions), target_q)

        self.critic_1_optimizer.zero_grad(set_to_none=True)
        critic_1_loss.backward()
        self.critic_1_optimizer.step()

        self.critic_2_optimizer.zero_grad(set_to_none=True)
        critic_2_loss.backward()
        self.critic_2_optimizer.step()

        actor_loss_value = 0.0
        actor_sac_loss_value = 0.0
        actor_sac_weighted_loss_value = 0.0
        actor_anchor_loss_value = 0.0
        actor_anchor_upright_mse_value = 0.0
        actor_anchor_swing_mse_value = 0.0
        actor_symmetry_loss_value = 0.0
        actor_symmetry_mse_value = 0.0
        actor_symmetry_samples_value = 0
        actor_centering_loss_value = 0.0
        actor_centering_violation_mse_value = 0.0
        actor_centering_samples_value = 0
        actor_noise_consistency_loss_value = 0.0
        actor_noise_consistency_mse_value = 0.0
        actor_noise_consistency_samples_value = 0
        actor_center_target_loss_value = 0.0
        actor_center_target_mse_value = 0.0
        actor_center_target_samples_value = 0
        actor_action_hold_loss_value = 0.0
        actor_action_hold_mse_value = 0.0
        actor_action_hold_samples_value = 0
        actor_projection_scale_value = 1.0
        actor_projected_mse_value = 0.0
        alpha_loss_value = 0.0
        if update_actor:
            self.critic_1.requires_grad_(False)
            self.critic_2.requires_grad_(False)
            new_actions, log_probs, mean_actions = self.actor.sample(states)
            actor_q = torch.minimum(
                self.critic_1(states, new_actions),
                self.critic_2(states, new_actions),
            )
            actor_sac_loss = (
                self.alpha.detach() * log_probs
                - actor_q / self.actor_q_scale
            ).mean()
            actor_anchor_loss = torch.zeros((), device=self.device)
            anchor_actions = None
            if (
                self.actor_anchor_upright_weight > 0.0
                or self.actor_anchor_swing_weight > 0.0
            ):
                if self.actor_anchor is None:
                    raise RuntimeError(
                        "actor_anchor_weight is positive but no actor anchor was set"
                    )
                with torch.no_grad():
                    _, _, anchor_actions = self.actor_anchor.sample(states)
                squared_error = (mean_actions - anchor_actions).pow(2).mean(
                    dim=1, keepdim=True
                )
                upright_mask, swing_mask = self._actor_anchor_regions(states)
                anchor_weights = torch.where(
                    upright_mask,
                    torch.full_like(
                        squared_error, self.actor_anchor_upright_weight
                    ),
                    torch.full_like(
                        squared_error, self.actor_anchor_swing_weight
                    ),
                )
                actor_anchor_loss = (anchor_weights * squared_error).mean()
                if upright_mask.any():
                    actor_anchor_upright_mse_value = float(
                        squared_error[upright_mask].mean().item()
                    )
                if swing_mask.any():
                    actor_anchor_swing_mse_value = float(
                        squared_error[swing_mask].mean().item()
                    )
            actor_symmetry_loss = torch.zeros((), device=self.device)
            if self.actor_symmetry_weight > 0.0:
                mirrored_states = mirror_observation_tensor(states)
                _, _, mirrored_mean_actions = self.actor.sample(mirrored_states)
                symmetry_error = (mean_actions + mirrored_mean_actions).pow(2)
                symmetry_mask = (
                    states[:, 2:3] >= self.actor_symmetry_upright_cosine
                )
                if symmetry_mask.any():
                    actor_symmetry_mse = symmetry_error[symmetry_mask].mean()
                    actor_symmetry_loss = (
                        self.actor_symmetry_weight * actor_symmetry_mse
                    )
                    actor_symmetry_mse_value = float(
                        actor_symmetry_mse.detach().item()
                    )
                    actor_symmetry_samples_value = int(symmetry_mask.sum().item())

            actor_centering_loss = torch.zeros((), device=self.device)
            if self.actor_centering_weight > 0.0:
                centering_mask = (
                    (states[:, 2:3] >= self.actor_centering_upright_cosine)
                    & (
                        states[:, 0:1].abs()
                        >= self.actor_centering_theta_min_normalized
                    )
                    & (
                        states[:, 3:4].abs()
                        <= self.actor_centering_theta_dot_max_normalized
                    )
                    & (
                        states[:, 4:5].abs()
                        <= self.actor_centering_alpha_dot_max_normalized
                    )
                )
                if centering_mask.any():
                    outward_action = torch.relu(
                        states[:, 0:1] * mean_actions
                    )
                    centering_violation_mse = outward_action[
                        centering_mask
                    ].pow(2).mean()
                    actor_centering_loss = (
                        self.actor_centering_weight * centering_violation_mse
                    )
                    actor_centering_violation_mse_value = float(
                        centering_violation_mse.detach().item()
                    )
                    actor_centering_samples_value = int(
                        centering_mask.sum().item()
                    )

            actor_noise_consistency_loss = torch.zeros((), device=self.device)
            if self.actor_noise_consistency_weight > 0.0:
                noise_mask = (
                    states[:, 2:3]
                    >= self.actor_noise_consistency_upright_cosine
                )
                if noise_mask.any():
                    noisy_states = states.clone()
                    noisy_states[:, 0:1] += (
                        torch.randn_like(noisy_states[:, 0:1])
                        * self.actor_noise_theta_std
                    )
                    alpha = torch.atan2(states[:, 1:2], states[:, 2:3])
                    noisy_alpha = alpha + (
                        torch.randn_like(alpha)
                        * self.actor_noise_alpha_rad_std
                    )
                    noisy_states[:, 1:2] = torch.sin(noisy_alpha)
                    noisy_states[:, 2:3] = torch.cos(noisy_alpha)
                    noisy_states[:, 3:4] += (
                        torch.randn_like(noisy_states[:, 3:4])
                        * self.actor_noise_theta_dot_std
                    )
                    noisy_states[:, 4:5] += (
                        torch.randn_like(noisy_states[:, 4:5])
                        * self.actor_noise_alpha_dot_std
                    )
                    _, _, noisy_mean_actions = self.actor.sample(noisy_states)
                    consistency_error = (
                        noisy_mean_actions - mean_actions.detach()
                    ).pow(2)
                    consistency_mse = consistency_error[noise_mask].mean()
                    actor_noise_consistency_loss = (
                        self.actor_noise_consistency_weight * consistency_mse
                    )
                    actor_noise_consistency_mse_value = float(
                        consistency_mse.detach().item()
                    )
                    actor_noise_consistency_samples_value = int(
                        noise_mask.sum().item()
                    )

            actor_center_target_loss = torch.zeros((), device=self.device)
            if self.actor_center_target_weight > 0.0:
                if anchor_actions is None:
                    raise RuntimeError(
                        "actor center target requires an actor anchor"
                    )
                center_target_mask = (
                    (states[:, 2:3] >= self.actor_centering_upright_cosine)
                    & (
                        states[:, 0:1].abs()
                        >= self.actor_centering_theta_min_normalized
                    )
                    & (
                        states[:, 3:4].abs()
                        <= self.actor_centering_theta_dot_max_normalized
                    )
                    & (
                        states[:, 4:5].abs()
                        <= self.actor_centering_alpha_dot_max_normalized
                    )
                )
                if center_target_mask.any():
                    target_actions = anchor_actions - (
                        self.actor_center_target_gain * states[:, 0:1]
                    )
                    action_low = self.actor.action_bias - self.actor.action_scale
                    action_high = self.actor.action_bias + self.actor.action_scale
                    target_actions = torch.maximum(
                        torch.minimum(target_actions, action_high), action_low
                    )
                    center_target_mse = (
                        mean_actions[center_target_mask]
                        - target_actions[center_target_mask]
                    ).pow(2).mean()
                    actor_center_target_loss = (
                        self.actor_center_target_weight * center_target_mse
                    )
                    actor_center_target_mse_value = float(
                        center_target_mse.detach().item()
                    )
                    actor_center_target_samples_value = int(
                        center_target_mask.sum().item()
                    )

            actor_action_hold_loss = torch.zeros((), device=self.device)
            if self.actor_action_hold_weight > 0.0:
                if states.shape[1] < 6:
                    raise RuntimeError(
                        "actor action hold requires an observed pending command"
                    )
                action_hold_mask = (
                    states[:, 2:3] >= self.actor_action_hold_upright_cosine
                ) & (
                    states[:, 3:4].abs()
                    <= self.actor_action_hold_theta_dot_max_normalized
                ) & (
                    states[:, 4:5].abs()
                    <= self.actor_action_hold_alpha_dot_max_normalized
                )
                if action_hold_mask.any():
                    action_hold_mse = (
                        mean_actions[action_hold_mask]
                        - states[:, 5:6][action_hold_mask].detach()
                    ).pow(2).mean()
                    actor_action_hold_loss = (
                        self.actor_action_hold_weight * action_hold_mse
                    )
                    actor_action_hold_mse_value = float(
                        action_hold_mse.detach().item()
                    )
                    actor_action_hold_samples_value = int(
                        action_hold_mask.sum().item()
                    )

            actor_loss = (
                self.actor_sac_weight * actor_sac_loss
                + actor_anchor_loss
                + actor_symmetry_loss
                + actor_centering_loss
                + actor_noise_consistency_loss
                + actor_center_target_loss
                + actor_action_hold_loss
            )
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
            (
                actor_projection_scale_value,
                actor_projected_mse_value,
            ) = self._project_actor_to_anchor(states)
            self.critic_1.requires_grad_(True)
            self.critic_2.requires_grad_(True)
            actor_loss_value = float(actor_loss.item())
            actor_sac_loss_value = float(actor_sac_loss.item())
            actor_sac_weighted_loss_value = float(
                (self.actor_sac_weight * actor_sac_loss).item()
            )
            actor_anchor_loss_value = float(actor_anchor_loss.item())
            actor_symmetry_loss_value = float(actor_symmetry_loss.item())
            actor_centering_loss_value = float(actor_centering_loss.item())
            actor_noise_consistency_loss_value = float(
                actor_noise_consistency_loss.item()
            )
            actor_center_target_loss_value = float(
                actor_center_target_loss.item()
            )
            actor_action_hold_loss_value = float(actor_action_hold_loss.item())

            alpha_loss = -(
                self.log_alpha * (log_probs.detach() + self.target_entropy)
            ).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()
            alpha_loss_value = float(alpha_loss.item())

        with torch.no_grad():
            for target, source in (
                (self.target_critic_1, self.critic_1),
                (self.target_critic_2, self.critic_2),
            ):
                for target_param, source_param in zip(
                    target.parameters(), source.parameters()
                ):
                    target_param.mul_(1.0 - self.tau)
                    target_param.add_(self.tau * source_param)

        return {
            "critic_1_loss": float(critic_1_loss.item()),
            "critic_2_loss": float(critic_2_loss.item()),
            "actor_loss": actor_loss_value,
            "actor_sac_loss": actor_sac_loss_value,
            "actor_sac_weighted_loss": actor_sac_weighted_loss_value,
            "actor_anchor_loss": actor_anchor_loss_value,
            "actor_anchor_upright_mse": actor_anchor_upright_mse_value,
            "actor_anchor_swing_mse": actor_anchor_swing_mse_value,
            "actor_symmetry_loss": actor_symmetry_loss_value,
            "actor_symmetry_mse": actor_symmetry_mse_value,
            "actor_symmetry_samples": actor_symmetry_samples_value,
            "actor_centering_loss": actor_centering_loss_value,
            "actor_centering_violation_mse": actor_centering_violation_mse_value,
            "actor_centering_samples": actor_centering_samples_value,
            "actor_noise_consistency_loss": actor_noise_consistency_loss_value,
            "actor_noise_consistency_mse": actor_noise_consistency_mse_value,
            "actor_noise_consistency_samples": actor_noise_consistency_samples_value,
            "actor_center_target_loss": actor_center_target_loss_value,
            "actor_center_target_mse": actor_center_target_mse_value,
            "actor_center_target_samples": actor_center_target_samples_value,
            "actor_action_hold_loss": actor_action_hold_loss_value,
            "actor_action_hold_mse": actor_action_hold_mse_value,
            "actor_action_hold_samples": actor_action_hold_samples_value,
            "actor_projection_scale": actor_projection_scale_value,
            "actor_projected_mse": actor_projected_mse_value,
            "alpha_loss": alpha_loss_value,
            "alpha": float(self.alpha.detach().item()),
        }

    def state_dict(self):
        return {
            "actor": self.actor.state_dict(),
            "critic_1": self.critic_1.state_dict(),
            "critic_2": self.critic_2.state_dict(),
            "target_critic_1": self.target_critic_1.state_dict(),
            "target_critic_2": self.target_critic_2.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_1_optimizer": self.critic_1_optimizer.state_dict(),
            "critic_2_optimizer": self.critic_2_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_anchor": (
                None if self.actor_anchor is None else self.actor_anchor.state_dict()
            ),
        }

    def load_state_dict(self, state):
        self.actor.load_state_dict(state["actor"])
        self.critic_1.load_state_dict(state["critic_1"])
        self.critic_2.load_state_dict(state["critic_2"])
        self.target_critic_1.load_state_dict(state["target_critic_1"])
        self.target_critic_2.load_state_dict(state["target_critic_2"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_1_optimizer.load_state_dict(state["critic_1_optimizer"])
        self.critic_2_optimizer.load_state_dict(state["critic_2_optimizer"])
        self.log_alpha.data.copy_(state["log_alpha"].to(self.device))
        self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
        anchor_state = state.get("actor_anchor")
        if anchor_state is not None:
            self.set_actor_anchor()
            self.actor_anchor.load_state_dict(anchor_state)
