import torch
import torch.nn as nn
from torch.distributions import Normal


class CriticNetwork(nn.Module):
    def __init__(
        self,
        state_dim=4,
        action_dim=1,
        hidden_dim=256,
    ):
        super().__init__()

        input_dim = state_dim + action_dim

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state, action):
        x = torch.cat(
            [state, action],
            dim=-1,
        )

        return self.network(x)


class ActorNetwork(nn.Module):
    def __init__(
        self,
        state_dim=4,
        action_dim=1,
        hidden_dim=256,
        action_low=-0.1,
        action_high=0.1,
    ):
        super().__init__()

        # Store actuator scaling as registered buffers so they follow the model
        # across CPU/GPU moves and are included in saved state dictionaries.
        action_low_tensor = torch.as_tensor(
            action_low,
            dtype=torch.float32,
        )
        action_high_tensor = torch.as_tensor(
            action_high,
            dtype=torch.float32,
        )

        self.register_buffer(
            "action_scale",
            (action_high_tensor - action_low_tensor) / 2.0,
        )
        self.register_buffer(
            "action_bias",
            (action_high_tensor + action_low_tensor) / 2.0,
        )

        # Shared feature layers
        self.feature_network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Gaussian policy outputs
        self.mean_layer = nn.Linear(
            hidden_dim,
            action_dim,
        )

        self.log_std_layer = nn.Linear(
            hidden_dim,
            action_dim,
        )

    def forward(self, state):
        features = self.feature_network(state)

        mean = self.mean_layer(features)

        log_std = self.log_std_layer(features)
        log_std = torch.clamp(
            log_std,
            min=-20,
            max=2,
        )

        return mean, log_std

    def sample(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()

        distribution = Normal(mean, std)

        # Reparameterized sample
        x = distribution.rsample()

        # Squash to [-1, 1]
        y = torch.tanh(x)

        # Scale to actuator range
        action = (
            y * self.action_scale
            + self.action_bias
        )

        # Gaussian log probability
        log_prob = distribution.log_prob(x)

        # Tanh + action scaling correction
        log_prob -= torch.log(
            self.action_scale
            * (1 - y.pow(2))
            + 1e-6
        )

        log_prob = log_prob.sum(
            dim=-1,
            keepdim=True,
        )

        # Deterministic action for evaluation/deployment
        mean_action = (
            torch.tanh(mean)
            * self.action_scale
            + self.action_bias
        )

        return action, log_prob, mean_action
