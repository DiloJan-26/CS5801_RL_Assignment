"""Generate reward-vs-episode plots from experiment results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from agents.utils import ensure_dir


plt.switch_backend("Agg")

PLOT_FILENAMES = {
    "reinforce": "reinforce_curve.png",
    "reinforce_baseline": "reinforce_baseline_curve.png",
    "a3c": "a3c_curve.png",
}


def parse_args():
    """Parse plotting arguments."""
    parser = argparse.ArgumentParser(
        description="Plot CS5801 reinforcement learning experiment results."
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory containing experiment CSV files.",
    )
    parser.add_argument(
        "--plots-dir",
        type=str,
        default="plots",
        help="Directory where PNG plots will be saved.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=100,
        help="Rolling window for reward smoothing.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output PNG resolution.",
    )
    return parser.parse_args()


def load_results(results_dir: Path) -> pd.DataFrame:
    """Load combined results if available, otherwise load individual CSVs."""
    combined_path = results_dir / "combined_results.csv"
    if combined_path.exists():
        dataframe = pd.read_csv(combined_path)
    else:
        frames = []
        for filename in (
            "reinforce_rewards.csv",
            "reinforce_baseline_rewards.csv",
            "a3c_rewards.csv",
        ):
            path = results_dir / filename
            if path.exists():
                frames.append(pd.read_csv(path))

        if not frames:
            raise FileNotFoundError(
                "No result CSV files found. Run experiments first with "
                "`python run_all.py` or `python run_experiment.py`."
            )
        dataframe = pd.concat(frames, ignore_index=True, sort=False)

    required_columns = {"algorithm", "seed", "episode", "reward"}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required result columns: {sorted(missing_columns)}")

    dataframe = dataframe.copy()
    dataframe["episode"] = dataframe["episode"].astype(int)
    dataframe["seed"] = dataframe["seed"].astype(int)
    dataframe["reward"] = dataframe["reward"].astype(float)
    return dataframe.sort_values(["algorithm", "seed", "episode"]).reset_index(
        drop=True
    )


def add_smoothed_reward(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Add rolling mean reward for each algorithm and seed."""
    dataframe = df.copy()
    dataframe["smoothed_reward"] = (
        dataframe.groupby(["algorithm", "seed"])["reward"]
        .transform(lambda series: series.rolling(window=window, min_periods=1).mean())
        .astype(float)
    )
    return dataframe


def save_single_algorithm_plot(
    df: pd.DataFrame,
    algorithm: str,
    plots_dir: Path,
    dpi: int,
) -> Path | None:
    """Save one smoothed reward curve plot for an algorithm."""
    algorithm_df = df[df["algorithm"] == algorithm]
    if algorithm_df.empty:
        return None

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 5))
    sns.lineplot(
        data=algorithm_df,
        x="episode",
        y="smoothed_reward",
        hue="seed",
        palette="tab10",
    )
    plt.title(f"{algorithm} Reward Curve")
    plt.xlabel("Episode")
    plt.ylabel("Reward, smoothed")
    plt.tight_layout()

    output_path = plots_dir / PLOT_FILENAMES[algorithm]
    plt.savefig(output_path, dpi=dpi)
    plt.close()
    return output_path


def save_comparison_plot(df: pd.DataFrame, plots_dir: Path, dpi: int) -> Path:
    """Save a comparison plot with mean and standard deviation bands."""
    grouped = (
        df.groupby(["algorithm", "episode"])["smoothed_reward"]
        .agg(mean_reward="mean", std_reward="std")
        .reset_index()
    )

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 5))
    for algorithm, algorithm_df in grouped.groupby("algorithm"):
        x_values = algorithm_df["episode"].to_numpy(dtype=float)
        mean_values = algorithm_df["mean_reward"].to_numpy(dtype=float)
        std_values = algorithm_df["std_reward"].fillna(0.0).to_numpy(dtype=float)
        plt.plot(x_values, mean_values, label=algorithm)
        if np.any(std_values > 0.0):
            plt.fill_between(
                x_values,
                mean_values - std_values,
                mean_values + std_values,
                alpha=0.2,
            )

    plt.title("Reward vs Episode Comparison")
    plt.xlabel("Episode")
    plt.ylabel("Smoothed reward")
    plt.legend(title="Algorithm")
    plt.tight_layout()

    output_path = plots_dir / "comparison_curve.png"
    plt.savefig(output_path, dpi=dpi)
    plt.close()
    return output_path


def main():
    """Load result CSVs and save all configured plots."""
    args = parse_args()
    results_dir = Path(args.results_dir)
    plots_dir = ensure_dir(args.plots_dir)

    results_df = load_results(results_dir)
    smoothed_df = add_smoothed_reward(results_df, args.window)

    saved_paths: list[Path] = []
    for algorithm in ("reinforce", "reinforce_baseline", "a3c"):
        path = save_single_algorithm_plot(
            smoothed_df,
            algorithm,
            plots_dir,
            args.dpi,
        )
        if path is not None:
            saved_paths.append(path)

    saved_paths.append(save_comparison_plot(smoothed_df, plots_dir, args.dpi))

    print("Saved plots:")
    for path in saved_paths:
        print(f"- {path}")


if __name__ == "__main__":
    main()
