"""Asynchronous Advantage Actor-Critic implementation for CPU training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributions import Normal

from agents.networks import ActorCriticNetwork
from agents.utils import append_episode_reward, save_episode_rewards, set_seed


@dataclass
class A3CConfig:
    """Configuration for Asynchronous Advantage Actor-Critic training."""

    env_id: str = "InvertedPendulum-v4"
    gamma: float = 0.99
    learning_rate: float = 1e-4
    episodes: int = 5000
    n_steps: int = 20
    workers: int = 2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.001
    max_grad_norm: float = 1.0
    progress_interval: int = 100
    output_csv: str = "results/a3c_rewards.csv"


class SharedAdam(torch.optim.Adam):
    """Adam optimizer whose state tensors can be shared across processes."""

    def __init__(
        self,
        params: Any,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        """Initialize Adam state tensors before moving them to shared memory."""
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
        for group in self.param_groups:
            for parameter in group["params"]:
                state = self.state[parameter]
                state["step"] = torch.zeros((), dtype=torch.float32)
                state["exp_avg"] = torch.zeros_like(parameter.data)
                state["exp_avg_sq"] = torch.zeros_like(parameter.data)

    def share_memory(self) -> "SharedAdam":
        """Move optimizer state tensors into shared memory."""
        for state in self.state.values():
            for value in state.values():
                if isinstance(value, torch.Tensor):
                    value.share_memory_()
        return self


def _select_action_and_value(
    model: ActorCriticNetwork,
    obs: np.ndarray,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample an action and return policy statistics plus value estimate."""
    obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
    mean, std, value = model(obs_tensor)
    distribution = Normal(mean, std)
    action = distribution.sample()
    log_prob = distribution.log_prob(action).sum(dim=-1)
    entropy = distribution.entropy().sum(dim=-1)
    return (
        action.detach().cpu().numpy().reshape(-1),
        log_prob.squeeze(),
        entropy.squeeze(),
        value.squeeze(),
    )


def _compute_bootstrapped_returns(
    rewards: list[float],
    bootstrap_value: float,
    gamma: float,
) -> torch.Tensor:
    """Compute n-step bootstrapped returns in reverse order."""
    returns: list[float] = []
    running_return = bootstrap_value
    for reward in reversed(rewards):
        running_return = reward + gamma * running_return
        returns.insert(0, running_return)
    return torch.tensor(returns, dtype=torch.float32)


def _apply_local_gradients_to_global(
    local_model: ActorCriticNetwork,
    global_model: ActorCriticNetwork,
    optimizer: torch.optim.Optimizer,
    optimizer_lock: Any,
    max_grad_norm: float,
) -> None:
    """Clip local gradients and apply them to the shared global model."""
    torch.nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=max_grad_norm)
    with optimizer_lock:
        optimizer.zero_grad()
        for local_param, global_param in zip(
            local_model.parameters(),
            global_model.parameters(),
        ):
            if local_param.grad is not None:
                global_param._grad = local_param.grad.detach().clone()
        optimizer.step()


def _a3c_worker(
    worker_id: int,
    base_seed: int,
    obs_dim: int,
    action_dim: int,
    global_model: ActorCriticNetwork,
    optimizer: torch.optim.Optimizer,
    global_episode_counter: Any,
    counter_lock: Any,
    optimizer_lock: Any,
    records_proxy: Any,
    config: A3CConfig,
) -> None:
    """Run one A3C worker process."""
    worker_seed = base_seed + worker_id * 1000
    env = None

    try:
        set_seed(worker_seed)
        env = gym.make(config.env_id)
        local_model = ActorCriticNetwork(obs_dim, action_dim)
        local_model.load_state_dict(global_model.state_dict())

        while True:
            with counter_lock:
                if global_episode_counter.value >= config.episodes:
                    break
                global_episode_counter.value += 1
                episode_number = int(global_episode_counter.value)

            obs, info = env.reset(seed=worker_seed + episode_number)
            episode_reward = 0.0
            done = False

            while not done:
                local_model.load_state_dict(global_model.state_dict())
                log_probs: list[torch.Tensor] = []
                entropies: list[torch.Tensor] = []
                values: list[torch.Tensor] = []
                rewards: list[float] = []

                for _ in range(config.n_steps):
                    action, log_prob, entropy, value = _select_action_and_value(
                        local_model,
                        obs,
                    )
                    next_obs, reward, terminated, truncated, info = env.step(action)
                    done = bool(terminated or truncated)
                    episode_reward += float(reward)

                    log_probs.append(log_prob)
                    entropies.append(entropy)
                    values.append(value)
                    rewards.append(float(reward))
                    obs = next_obs

                    if done:
                        break

                if done:
                    bootstrap_value = 0.0
                else:
                    with torch.no_grad():
                        _, _, next_value = local_model(
                            torch.tensor(obs, dtype=torch.float32)
                        )
                        bootstrap_value = float(next_value.squeeze().item())

                returns = _compute_bootstrapped_returns(
                    rewards,
                    bootstrap_value,
                    config.gamma,
                )
                log_probs_t = torch.stack(log_probs).reshape(-1)
                entropies_t = torch.stack(entropies).reshape(-1)
                values_t = torch.stack(values).reshape(-1)
                advantages = returns - values_t

                actor_loss = -torch.sum(log_probs_t * advantages.detach())
                critic_loss = F.mse_loss(values_t, returns)
                entropy_bonus = torch.sum(entropies_t)
                total_loss = (
                    actor_loss
                    + config.value_loss_coef * critic_loss
                    - config.entropy_coef * entropy_bonus
                )

                local_model.zero_grad()
                total_loss.backward()
                _apply_local_gradients_to_global(
                    local_model,
                    global_model,
                    optimizer,
                    optimizer_lock,
                    config.max_grad_norm,
                )

            records_proxy.append(
                {
                    "algorithm": "a3c",
                    "seed": int(base_seed),
                    "episode": int(episode_number),
                    "reward": float(episode_reward),
                    "worker": int(worker_id),
                }
            )

            if episode_number % config.progress_interval == 0:
                print(
                    f"[A3C] seed={base_seed} "
                    f"episode={episode_number}/{config.episodes} "
                    f"worker={worker_id} reward={episode_reward:.3f}"
                )
    except Exception as exc:
        print(f"[A3C worker {worker_id}] error: {exc}")
        raise
    finally:
        if env is not None:
            env.close()


def train_a3c(
    seeds: list[int],
    episodes: int = 5000,
    env_id: str = "InvertedPendulum-v4",
    output_csv: str | Path = "results/a3c_rewards.csv",
    workers: int = 2,
    n_steps: int = 20,
    progress_interval: int = 100,
) -> pd.DataFrame:
    """Train A3C for each seed and save episode rewards."""
    all_records: list[dict[str, Any]] = []

    for seed in seeds:
        set_seed(seed)
        env = gym.make(env_id)
        try:
            obs_dim = env.observation_space.shape[0]
            action_dim = env.action_space.shape[0]
        finally:
            env.close()

        config = A3CConfig(
            env_id=env_id,
            episodes=episodes,
            n_steps=n_steps,
            workers=workers,
            progress_interval=progress_interval,
            output_csv=str(output_csv),
        )

        global_model = ActorCriticNetwork(obs_dim, action_dim)
        global_model.share_memory()
        optimizer = SharedAdam(
            global_model.parameters(),
            lr=config.learning_rate,
        ).share_memory()

        ctx = mp.get_context("spawn")
        global_episode_counter = ctx.Value("i", 0)
        counter_lock = ctx.Lock()
        optimizer_lock = ctx.Lock()
        manager = ctx.Manager()
        records_proxy = manager.list()
        processes = []

        try:
            for worker_id in range(config.workers):
                process = ctx.Process(
                    target=_a3c_worker,
                    args=(
                        worker_id,
                        seed,
                        obs_dim,
                        action_dim,
                        global_model,
                        optimizer,
                        global_episode_counter,
                        counter_lock,
                        optimizer_lock,
                        records_proxy,
                        config,
                    ),
                )
                process.start()
                processes.append(process)

            for process in processes:
                process.join()

            failed_exitcodes = [
                process.exitcode
                for process in processes
                if process.exitcode not in (0, None)
            ]
            if failed_exitcodes:
                raise RuntimeError(
                    f"A3C worker process failed with exit codes: {failed_exitcodes}"
                )

            seed_records = list(records_proxy)
            seed_records.sort(key=lambda record: record["episode"])
            all_records.extend(seed_records)
        finally:
            if hasattr(manager, "shutdown"):
                manager.shutdown()

    return save_episode_rewards(all_records, output_csv)


if __name__ == "__main__":
    train_a3c(
        seeds=[1],
        episodes=5,
        workers=2,
        output_csv="results/a3c_smoke_test.csv",
    )
