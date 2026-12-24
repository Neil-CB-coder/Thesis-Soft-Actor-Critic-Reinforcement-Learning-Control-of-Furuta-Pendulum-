import copy
import numpy as np
import torch
import torch.nn.functional as F

from networks import ActorNetwork, CriticNetwork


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
        actor_anchor_weight=0.0,
        actor_anchor_max_mse=None,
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
        actor_anchor_loss_value = 0.0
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
            if self.actor_anchor_weight > 0.0:
                if self.actor_anchor is None:
                    raise RuntimeError(
                        "actor_anchor_weight is positive but no actor anchor was set"
                    )
                with torch.no_grad():
                    _, _, anchor_actions = self.actor_anchor.sample(states)
                actor_anchor_loss = F.mse_loss(mean_actions, anchor_actions)
            actor_loss = (
                actor_sac_loss
                + self.actor_anchor_weight * actor_anchor_loss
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
            actor_anchor_loss_value = float(actor_anchor_loss.item())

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
            "actor_anchor_loss": actor_anchor_loss_value,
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
