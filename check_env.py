"""Verify the Gymnasium MuJoCo environment setup for the assignment."""

import argparse
import platform
import random
import sys

import gymnasium as gym
import numpy as np
import torch


def parse_args():
    """Parse environment-check configuration."""
    parser = argparse.ArgumentParser(
        description="Check the Gymnasium MuJoCo environment setup."
    )
    parser.add_argument(
        "--env-id",
        default="InvertedPendulum-v4",
        help="Gymnasium environment id to verify.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Random seed used for the environment check.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=5,
        help="Number of random rollout steps to run.",
    )
    return parser.parse_args()


def main():
    """Run a short environment verification rollout."""
    args = parse_args()

    print("CS5801 RL Assignment - Environment Check")
    print("=" * 45)
    print(f"Python version: {sys.version}")
    print(f"Platform: {platform.platform()}")
    print(f"Torch version: {torch.__version__}")
    print(f"NumPy version: {np.__version__}")
    print(f"Gymnasium version: {getattr(gym, '__version__', 'unavailable')}")
    print(f"Environment id: {args.env_id}")
    print(f"Seed: {args.seed}")
    print(f"Steps: {args.steps}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = None
    try:
        env = gym.make(args.env_id)

        print("\nEnvironment spaces")
        print(f"Observation space: {env.observation_space}")
        print(f"Action space: {env.action_space}")
        print(f"Observation shape: {env.observation_space.shape}")
        print(f"Action shape: {env.action_space.shape}")
        print(f"Action low: {env.action_space.low}")
        print(f"Action high: {env.action_space.high}")

        obs, info = env.reset(seed=args.seed)

        print("\nInitial reset")
        print(f"Observation type: {type(obs)}")
        print(f"Observation shape: {getattr(obs, 'shape', None)}")
        print(f"First observation values: {obs}")
        print(f"Info keys: {list(info.keys())}")

        print("\nRandom rollout")
        for i in range(args.steps):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            print(
                f"Step {i + 1}: action={action}, reward={reward}, "
                f"terminated={terminated}, truncated={truncated}"
            )

            if terminated or truncated:
                obs, info = env.reset(seed=args.seed + i + 1)
                print(f"Reset after step {i + 1} with seed {args.seed + i + 1}.")

    except Exception as exc:
        print("\nEnvironment check failed.")
        print(
            "MuJoCo or Gymnasium may not be installed correctly. "
            "Confirm that the project dependencies were installed with "
            "`pip install -r requirements.txt` and that "
            "`gymnasium[mujoco]==1.3.0` is available."
        )
        print(f"Original error: {exc}")
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
