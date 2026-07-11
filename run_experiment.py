"""Command-line entry point for running a single RL experiment."""

import argparse
from pathlib import Path

from agents.a3c import train_a3c
from agents.reinforce import train_reinforce
from agents.reinforce_baseline import train_reinforce_baseline
from agents.utils import ensure_dir


def parse_args():
    """Parse experiment configuration arguments."""
    parser = argparse.ArgumentParser(
        description="Run one reinforcement learning experiment."
    )
    parser.add_argument(
        "--algo",
        choices=["reinforce", "baseline", "a3c"],
        required=True,
        help="Algorithm to run.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5000,
        help="Number of training episodes.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[1, 2, 3, 5, 8],
        help="One or more random seeds.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Number of workers for A3C experiments.",
    )
    parser.add_argument(
        "--outdir",
        default="results",
        help="Directory for experiment output files.",
    )
    return parser.parse_args()


def main():
    """Dispatch the requested experiment."""
    args = parse_args()
    outdir = ensure_dir(args.outdir)

    if args.algo == "reinforce":
        output_csv = Path(outdir) / "reinforce_rewards.csv"
        train_reinforce(
            seeds=args.seeds,
            episodes=args.episodes,
            output_csv=output_csv,
        )
        return

    if args.algo == "baseline":
        train_reinforce_baseline(
            seeds=args.seeds,
            episodes=args.episodes,
            output_csv=Path(args.outdir) / "reinforce_baseline_rewards.csv",
            progress_interval=100,
        )
        return

    if args.algo == "a3c":
        train_a3c(
            seeds=args.seeds,
            episodes=args.episodes,
            output_csv=Path(args.outdir) / "a3c_rewards.csv",
            workers=args.workers,
            n_steps=20,
            progress_interval=100,
        )
        return


if __name__ == "__main__":
    main()
