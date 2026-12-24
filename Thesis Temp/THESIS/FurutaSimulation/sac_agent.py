import copy
import torch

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
        gamma=0.99,
        tau=0.005,
        alpha_learning_rate=3e-4,
    ):
        # Device
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # SAC hyperparameters
        self.gamma = gamma
        self.tau = tau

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

        # Optimizers
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=learning_rate,
        )

        self.critic_1_optimizer = torch.optim.Adam(
            self.critic_1.parameters(),
            lr=learning_rate,
        )

        self.critic_2_optimizer = torch.optim.Adam(
            self.critic_2.parameters(),
            lr=learning_rate,
        )

    @property
    def alpha(self):
        return self.log_alpha.exp()
