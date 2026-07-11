"""Command-line entry point for running a single RL experiment."""

import argparse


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
        required=True,
        help="One or more random seeds.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Number of workers for A3C experiments.",
    )
    return parser.parse_args()


def main():
    """Print parsed arguments until experiment logic is implemented."""
    args = parse_args()
    print("Parsed experiment arguments:")
    print(f"  algo: {args.algo}")
    print(f"  episodes: {args.episodes}")
    print(f"  seeds: {args.seeds}")
    print(f"  workers: {args.workers}")
    print("Experiment implementation will be added in later phases.")


if __name__ == "__main__":
    main()
