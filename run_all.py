"""Run all reinforcement learning experiments sequentially."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from agents.a3c import train_a3c
from agents.reinforce import train_reinforce
from agents.reinforce_baseline import train_reinforce_baseline
from agents.utils import ensure_dir


def parse_args():
    """Parse full experiment-suite arguments."""
    parser = argparse.ArgumentParser(
        description="Run all CS5801 reinforcement learning experiments."
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5000,
        help="Number of training episodes per algorithm and seed.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[1, 2, 3, 5, 8],
        help="Random seeds to evaluate.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Number of CPU worker processes for A3C.",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="results",
        help="Directory for experiment CSV outputs.",
    )
    parser.add_argument(
        "--env-id",
        type=str,
        default="InvertedPendulum-v4",
        help="Gymnasium environment id.",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=100,
        help="Episode interval for progress logging.",
    )
    return parser.parse_args()


def main():
    """Run all algorithms and save a combined results file."""
    args = parse_args()
    outdir = ensure_dir(args.outdir)

    print("CS5801 RL Assignment - Full Experiment Suite")
    print(f"Environment: {args.env_id}")
    print(f"Episodes: {args.episodes}")
    print(f"Seeds: {args.seeds}")
    print(f"A3C workers: {args.workers}")
    print(f"Output directory: {outdir}")

    start_time = time.time()

    print("\nStarting REINFORCE...")
    reinforce_df = train_reinforce(
        seeds=args.seeds,
        episodes=args.episodes,
        env_id=args.env_id,
        output_csv=outdir / "reinforce_rewards.csv",
        progress_interval=args.progress_interval,
    )

    print("\nStarting REINFORCE with baseline...")
    baseline_df = train_reinforce_baseline(
        seeds=args.seeds,
        episodes=args.episodes,
        env_id=args.env_id,
        output_csv=outdir / "reinforce_baseline_rewards.csv",
        progress_interval=args.progress_interval,
    )

    print("\nStarting A3C...")
    a3c_df = train_a3c(
        seeds=args.seeds,
        episodes=args.episodes,
        env_id=args.env_id,
        output_csv=outdir / "a3c_rewards.csv",
        workers=args.workers,
        n_steps=20,
        progress_interval=args.progress_interval,
    )

    combined_df = pd.concat(
        [reinforce_df, baseline_df, a3c_df],
        ignore_index=True,
        sort=False,
    )
    required_columns = ["algorithm", "seed", "episode", "reward"]
    missing_columns = [
        column for column in required_columns if column not in combined_df.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing required result columns: {missing_columns}")

    combined_df = combined_df.sort_values(
        ["algorithm", "seed", "episode"],
    ).reset_index(drop=True)
    combined_output = Path(outdir) / "combined_results.csv"
    combined_df.to_csv(combined_output, index=False)

    elapsed_minutes = (time.time() - start_time) / 60.0
    print(f"\nCombined results saved to: {combined_output}")
    print(f"Combined results shape: {combined_df.shape}")
    print(f"Elapsed time: {elapsed_minutes:.2f} minutes")


if __name__ == "__main__":
    main()
