# CS5801 Reinforcement Learning Assignment

This repository contains the project skeleton for a master's-level Advanced AI
assignment on policy-gradient reinforcement learning methods. The completed
project will compare three PyTorch-based agents on the Gymnasium MuJoCo
`InvertedPendulum-v4` control task.

## Project Scope

The algorithms to be implemented in later phases are:

- REINFORCE
- REINFORCE with state-value baseline subtraction
- Asynchronous Advantage Actor-Critic (A3C)

The planned experimental configuration is:

- Environment: `InvertedPendulum-v4`
- Seeds: `1, 2, 3, 5, 8`
- Episodes: `5000`

## Repository Structure

- `agents/`: algorithm modules, neural network definitions, and shared helpers.
- `results/`: experiment output files generated during training.
- `plots/`: generated visualizations.
- `report/`: assignment report materials.
- `tutorial_original/`: original tutorial or reference materials kept separate
  from the project implementation.

## Setup

Create and activate a Python virtual environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

MuJoCo support is provided through `gymnasium[mujoco]==1.3.0`. If setup is done
in Google Colab, install the same requirements before running experiments.

## Environment Check

Verify the local Gymnasium MuJoCo setup before implementing or running agents:

```bash
python check_env.py
python check_env.py --steps 10 --seed 1
```

## Running Basic REINFORCE

Run a short smoke test before launching full experiments:

```bash
python run_experiment.py --algo reinforce --episodes 20 --seeds 1
```

Run the full planned REINFORCE experiment in Colab:

```bash
python run_experiment.py --algo reinforce --episodes 5000 --seeds 1 2 3 5 8
```

Results are saved to `results/reinforce_rewards.csv`. Full 5000-episode
training should be done in Colab, not on the low-RAM local machine.

## Running REINFORCE with Baseline

Run a short baseline-subtraction smoke test:

```bash
python run_experiment.py --algo baseline --episodes 20 --seeds 1
```

Run the full planned baseline experiment in Colab:

```bash
python run_experiment.py --algo baseline --episodes 5000 --seeds 1 2 3 5 8
```

Results are saved to `results/reinforce_baseline_rewards.csv`. This version
learns a value baseline `V(s_t)` and uses the advantage `G_t - V(s_t)`. Full
training should be done in Colab.

## Running A3C

Run a short A3C smoke test as a Python script:

```bash
python run_experiment.py --algo a3c --episodes 20 --seeds 1 --workers 2
```

Run the full planned A3C experiment in Colab:

```bash
python run_experiment.py --algo a3c --episodes 5000 --seeds 1 2 3 5 8 --workers 2
```

Results are saved to `results/a3c_rewards.csv`. A3C uses multiple CPU worker
processes and should be run as a Python script in Colab. Do not run A3C inside
an interactive notebook cell directly.

For A3C smoke tests, use:

```bash
python -m agents.a3c
```

Do not use:

```bash
python agents/a3c.py
```

## Running All Experiments and Generating Plots

Run a small end-to-end smoke test:

```bash
python run_all.py --episodes 20 --seeds 1 2 --workers 2
python plot_results.py --window 10
```

Run the full assignment experiment suite in Colab:

```bash
python run_all.py --episodes 5000 --seeds 1 2 3 5 8 --workers 2
python plot_results.py --window 100
```

The full run writes `results/combined_results.csv`. Plot generation writes:

- `plots/reinforce_curve.png`
- `plots/reinforce_baseline_curve.png`
- `plots/a3c_curve.png`
- `plots/comparison_curve.png`

## Colab Training Note

The full training runs are expected to be computationally expensive. Later
phases may run the 5000-episode experiments in Colab and export result files
back into the local `results/` directory for plotting and reporting.

## Planned Commands

The following commands are placeholders in Phase 1 and will become functional
as the implementation is completed:

```bash
python check_env.py
python run_experiment.py --algo reinforce --episodes 20 --seeds 1
python run_experiment.py --algo baseline --episodes 20 --seeds 1
python run_experiment.py --algo a3c --episodes 50 --seeds 1 --workers 2
python run_all.py --episodes 5000 --seeds 1 2 3 5 8 --workers 2
python plot_results.py
```
