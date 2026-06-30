# Reinforcement Learning — Course Labs

Practical implementations of core reinforcement learning algorithms, from tabular
methods to deep and offline RL, with experiments and write-ups for each lab.

> Course: **Reinforcement Learning** · Computer Science (ML & AI), AGH UST (2026)

## Labs

| # | Folder | Topic | Description |
|---|---|---|---|
| 01 | `Lab1/` | Multi-armed bandits | ε-greedy / UCB and related strategies, with regret and non-stationarity experiments |
| 02 | `Lab2/` | Off-policy *n*-step SARSA | Tabular control on a track-cornering task |
| 03 | `Lab3/` | Monte Carlo Tree Search | MCTS agent for the game of *Isolation* |
| 04 | `Lab4/` | Actor–Critic TD(0) | Policy-gradient actor–critic on CartPole and LunarLander |
| 05 | `Lab5/` | SAC + HER | Soft Actor-Critic with Hindsight Experience Replay |
| 06 | `Lab6/` | Decision Transformer | Offline RL as sequence modelling |
| 07 | `Lab7/` | GRPO & reward hacking | Group Relative Policy Optimization and reward-hacking analysis |

Each lab contains its source, a short report (`sprawozdanie` / `wytlumaczenie`),
and curated result figures under `Lab*/results/` or `Lab*/plots/`. Demo rollouts
for Lab4 are in `Lab4/results/*.gif`.

## Tech stack

- **Python 3** with **NumPy** and **Matplotlib**
- **PyTorch** — deep RL (Lab4–7)
- **Gymnasium** — environments (CartPole, LunarLander, …)
- **TensorBoard** — training logs

## Running

Most labs are standalone scripts; later labs declare their own dependencies
(`Lab*/requirements.txt`). Typical run:

```bash
cd Lab1
python experiment_0_baseline.py
```

## Notes on excluded artifacts

To keep the repository lightweight, the following are intentionally **not**
committed (see `.gitignore`): virtual environments and caches, TensorBoard
`runs/`, model checkpoints (`*.pt`, `*.keras`), large offline-RL datasets
(`*.hdf5` — e.g. `Lab6/datasets/`, downloadable via the lab's data source), the
Hugging Face cache, and the per-episode training-progress frame dumps. Final
figures and reports are kept.
