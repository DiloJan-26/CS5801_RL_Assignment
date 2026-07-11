"""REINFORCE with learned state-value baseline subtraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.distributions import Normal

from agents.networks import ActorCriticNetwork
from agents.utils import (
    append_episode_reward,
    compute_discounted_returns,
    save_episode_rewards,
    set_seed,
)


@dataclass
class ReinforceBaselineConfig:
    """Configuration for REINFORCE with a learned value baseline."""

    env_id: str = "InvertedPendulum-v4"
    gamma: float = 0.99
    learning_rate: float = 1e-4
    episodes: int = 5000
    value_loss_coef: float = 0.5
    progress_interval: int = 100
    normalize_returns: bool = False
    normalize_advantages: bool = False
    output_csv: str = "results/reinforce_baseline_rewards.csv"


class REINFORCEBaselineAgent:
    """REINFORCE agent using V(s_t) as a learned baseline."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: ReinforceBaselineConfig,
    ) -> None:
        """Create the actor-critic network, optimizer, and episode buffers."""
        self.config = config
        self.net = ActorCriticNetwork(obs_dim, action_dim)
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=config.learning_rate,
        )
        self.log_probs: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []
        self.rewards: list[float] = []

    def sample_action(self, obs: np.ndarray) -> np.ndarray:
        """Sample an action and store log-probability and value estimate."""
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
        mean, std, value = self.net(obs_tensor)
        distribution = Normal(mean, std)
        action = distribution.sample()
        log_prob = distribution.log_prob(action).sum(dim=-1)

        self.log_probs.append(log_prob.squeeze())
        self.values.append(value.squeeze())
        return action.detach().cpu().numpy().reshape(-1)

    def update(self) -> dict[str, float]:
        """Update actor and critic from one completed episode."""
        if not self.rewards:
            return {
                "total_loss": 0.0,
                "actor_loss": 0.0,
                "critic_loss": 0.0,
                "episode_return": 0.0,
            }

        returns = compute_discounted_returns(
            self.rewards,
            gamma=self.config.gamma,
            normalize=self.config.normalize_returns,
        )
        log_probs = torch.stack(self.log_probs).reshape(-1)
        values = torch.stack(self.values).reshape(-1)
        returns = returns.reshape(-1)

        advantages = returns - values
        if self.config.normalize_advantages:
            advantages = (
                advantages - advantages.mean()
            ) / (advantages.std(unbiased=False) + 1e-8)

        actor_loss = -torch.sum(log_probs * advantages.detach())
        critic_loss = F.mse_loss(values, returns)
        total_loss = actor_loss + self.config.value_loss_coef * critic_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
        self.optimizer.step()

        episode_return = sum(self.rewards)
        self.log_probs.clear()
        self.values.clear()
        self.rewards.clear()

        return {
            "total_loss": float(total_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
            "episode_return": float(episode_return),
        }


def train_reinforce_baseline(
    seeds: list[int],
    episodes: int = 5000,
    env_id: str = "InvertedPendulum-v4",
    output_csv: str | Path = "results/reinforce_baseline_rewards.csv",
    progress_interval: int = 100,
) -> pd.DataFrame:
    """Train REINFORCE with value baseline for each seed and save rewards."""
    records: list[dict[str, Any]] = []

    for seed in seeds:
        set_seed(seed)
        env = gym.make(env_id)
        try:
            obs_dim = env.observation_space.shape[0]
            action_dim = env.action_space.shape[0]
            config = ReinforceBaselineConfig(
                env_id=env_id,
                episodes=episodes,
                progress_interval=progress_interval,
                output_csv=str(output_csv),
            )
            agent = REINFORCEBaselineAgent(obs_dim, action_dim, config)

            for episode in range(1, episodes + 1):
                obs, info = env.reset(seed=seed)
                done = False

                while not done:
                    action = agent.sample_action(obs)
                    obs, reward, terminated, truncated, info = env.step(action)
                    agent.rewards.append(float(reward))
                    done = bool(terminated or truncated)

                metrics = agent.update()
                append_episode_reward(
                    records,
                    "reinforce_baseline",
                    seed,
                    episode,
                    metrics["episode_return"],
                )

                if episode % progress_interval == 0:
                    print(
                        f"[BASELINE] seed={seed} "
                        f"episode={episode}/{episodes} "
                        f"reward={metrics['episode_return']:.3f} "
                        f"total_loss={metrics['total_loss']:.6f} "
                        f"actor_loss={metrics['actor_loss']:.6f} "
                        f"critic_loss={metrics['critic_loss']:.6f}"
                    )
        finally:
            env.close()

    return save_episode_rewards(records, output_csv)


if __name__ == "__main__":
    train_reinforce_baseline(
        seeds=[1],
        episodes=5,
        output_csv="results/reinforce_baseline_smoke_test.csv",
    )
