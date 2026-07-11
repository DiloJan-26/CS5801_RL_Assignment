"""Basic REINFORCE implementation for continuous-control experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from agents.networks import PolicyNetwork
from agents.utils import (
    append_episode_reward,
    compute_discounted_returns,
    ensure_dir,
    save_episode_rewards,
    set_seed,
)


@dataclass
class ReinforceConfig:
    """Configuration for vanilla REINFORCE training."""

    env_id: str = "InvertedPendulum-v4"
    gamma: float = 0.99
    learning_rate: float = 1e-4
    episodes: int = 5000
    progress_interval: int = 100
    normalize_returns: bool = False
    output_csv: str = "results/reinforce_rewards.csv"


class REINFORCEAgent:
    """Vanilla REINFORCE agent with a Gaussian policy network."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: ReinforceConfig,
    ) -> None:
        """Create the policy network, optimizer, and episode buffers."""
        self.config = config
        self.action_dim = action_dim
        self.policy = PolicyNetwork(obs_dim, action_dim)
        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=config.learning_rate,
        )
        self.log_probs: list[torch.Tensor] = []
        self.rewards: list[float] = []

    def sample_action(self, obs: np.ndarray) -> np.ndarray:
        """Sample one action from the current policy and store its log-prob."""
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
        distribution = self.policy.get_distribution(obs_tensor)
        action = distribution.sample()
        log_prob = distribution.log_prob(action).sum(dim=-1)
        self.log_probs.append(log_prob.squeeze())
        return action.detach().cpu().numpy().reshape(self.action_dim)

    def update(self) -> dict[str, float]:
        """Update the policy from the stored episode trajectory."""
        if not self.rewards:
            return {"loss": 0.0, "episode_return": 0.0}

        returns = compute_discounted_returns(
            self.rewards,
            gamma=self.config.gamma,
            normalize=self.config.normalize_returns,
        )
        log_probs = torch.stack(self.log_probs).reshape_as(returns)
        loss = -torch.sum(log_probs * returns)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        episode_return = sum(self.rewards)
        self.log_probs.clear()
        self.rewards.clear()

        return {
            "loss": float(loss.item()),
            "episode_return": float(episode_return),
        }


def train_reinforce(
    seeds: list[int],
    episodes: int = 5000,
    env_id: str = "InvertedPendulum-v4",
    output_csv: str | Path = "results/reinforce_rewards.csv",
    progress_interval: int = 100,
) -> pd.DataFrame:
    """Train vanilla REINFORCE for each seed and save episode rewards."""
    records: list[dict[str, Any]] = []
    output_path = Path(output_csv)
    ensure_dir(output_path.parent)

    for seed in seeds:
        set_seed(seed)
        env = gym.make(env_id)
        try:
            obs_shape = env.observation_space.shape
            action_shape = env.action_space.shape
            if obs_shape is None or action_shape is None:
                raise ValueError("REINFORCE requires continuous Box spaces.")

            obs_dim = int(np.prod(obs_shape))
            action_dim = int(np.prod(action_shape))
            config = ReinforceConfig(
                env_id=env_id,
                episodes=episodes,
                progress_interval=progress_interval,
                output_csv=str(output_path),
            )
            agent = REINFORCEAgent(obs_dim, action_dim, config)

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
                    "reinforce",
                    seed,
                    episode,
                    metrics["episode_return"],
                )

                if episode % progress_interval == 0:
                    print(
                        f"[REINFORCE] seed={seed} "
                        f"episode={episode}/{episodes} "
                        f"reward={metrics['episode_return']:.3f} "
                        f"loss={metrics['loss']:.6f}"
                    )
        finally:
            env.close()

    return save_episode_rewards(records, output_path)


if __name__ == "__main__":
    train_reinforce(
        seeds=[1],
        episodes=5,
        output_csv="results/reinforce_smoke_test.csv",
    )
