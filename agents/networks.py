"""Neural network definitions for policy and value-function agents."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


EPS = 1e-6


class PolicyNetwork(nn.Module):
    """Gaussian policy network for vanilla REINFORCE."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim1: int = 16,
        hidden_dim2: int = 32,
    ) -> None:
        """Initialize the shared feature layers and Gaussian policy heads."""
        super().__init__()
        self.shared_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim1),
            nn.Tanh(),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden_dim2, action_dim)
        self.std_head = nn.Linear(hidden_dim2, action_dim)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the Gaussian mean and standard deviation for observations."""
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        obs = obs.to(dtype=torch.float32)
        features = self.shared_net(obs)
        mean = self.mean_head(features)
        std = F.softplus(self.std_head(features)) + EPS
        return mean, std

    def get_distribution(self, obs: torch.Tensor) -> Normal:
        """Build a Normal action distribution for the given observations."""
        mean, std = self.forward(obs)
        return Normal(mean, std)


class ActorCriticNetwork(nn.Module):
    """Shared Gaussian actor-critic network for baseline REINFORCE and A3C."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
    ) -> None:
        """Initialize shared feature layers plus actor and value heads."""
        super().__init__()
        self.shared_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.std_head = nn.Linear(hidden_dim, action_dim)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return Gaussian parameters and state-value estimates."""
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        obs = obs.to(dtype=torch.float32)
        features = self.shared_net(obs)
        mean = self.mean_head(features)
        std = F.softplus(self.std_head(features)) + EPS
        value = self.value_head(features).squeeze(-1)
        return mean, std, value

    def get_distribution(self, obs: torch.Tensor) -> Normal:
        """Build a Normal action distribution for the given observations."""
        mean, std, _ = self.forward(obs)
        return Normal(mean, std)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or select an action and return policy statistics and value."""
        mean, std, value = self.forward(obs)
        distribution = Normal(mean, std)
        if deterministic:
            action = mean
        else:
            action = distribution.rsample()
        log_prob = distribution.log_prob(action).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        return action, log_prob, entropy, value

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate existing actions under the current policy distribution."""
        mean, std, value = self.forward(obs)
        distribution = Normal(mean, std)
        log_prob = distribution.log_prob(actions).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        return log_prob, entropy, value
